//! Real disk/byte-backed dictionary & overlay loader for:
//! - `TNDAT1`: core Double-Array Trie dictionary (2-byte ASCII Xiaohe code transitions)
//! - `TNSHD1`: overlay shards (`EXT` / `CONTACTS` / `APPS`)
//! - `TNENW1`: dual-layout 14-key English whitelist (`Standard14` / `LowConflict14`)
//!
//! Enforces `readable_source_mask` BEFORE merging duplicate `(visible_text, consumed_keys)` entries,
//! merging `source_flags` via bitwise OR (union) and `allowed_flows` via bitwise AND (intersection),
//! and guaranteeing that any entry inheriting `SOURCE_CONTACTS` stays `FLOW_LOCAL_DECODE` only.

use crate::binary_format::{
    BinaryFormatError, CommonHeader, MmapTndat, TndatFile, TndatPostingIndex, TndatSyllable,
    TndatWordEntry, TndatWordEntryRef, TnenwEntry, TnenwFile, TnshdEntry, TnshdFile,
    FORMAT_VERSION_V1, MAGIC_TNDAT1, TNDAT1_HEADER_SIZE,
};
use crate::engine::{FLOW_LOCAL_DECODE, SOURCE_APPS, SOURCE_CONTACTS, SOURCE_CORE, SOURCE_USER};
use crate::xiaohe_table::{xiaohe_table_sha256, LayoutId, XiaoheTable};
use std::collections::{BTreeMap, HashMap};
use xxhash_rust::xxh3::xxh3_64_with_seed;

/// Merges two `(source_flags, allowed_flows)` pairs according to P0 contract:
/// - `source_flags`: bitwise OR (union)
/// - `allowed_flows`: bitwise AND (intersection)
/// - `SOURCE_CONTACTS` strictly pins `allowed_flows` to `FLOW_LOCAL_DECODE` only.
#[inline]
pub fn merge_entry_masks(src_a: u32, flows_a: u32, src_b: u32, flows_b: u32) -> (u32, u32) {
    let source_flags = src_a | src_b;
    let mut allowed_flows = flows_a & flows_b;
    if source_flags & SOURCE_CONTACTS != 0 {
        allowed_flows &= FLOW_LOCAL_DECODE;
    }
    (source_flags, allowed_flows)
}

#[inline]
pub fn sanitize_entry_flows(source_flags: u32, allowed_flows: u32) -> u32 {
    if source_flags & SOURCE_CONTACTS != 0 {
        allowed_flows & FLOW_LOCAL_DECODE
    } else {
        allowed_flows
    }
}

pub const SCENE_ID_GENERAL: u8 = 0;
pub const SCENE_ID_CHAT: u8 = 1;
pub const SCENE_ID_DOC_FORMAL: u8 = 2;
pub const SCENE_ID_CODE_TERMINAL: u8 = 3;

const SCENE_BIT_CHAT: u8 = 1 << 0;
const SCENE_BIT_DOC_FORMAL: u8 = 1 << 1;
const SCENE_BIT_CODE_TERMINAL: u8 = 1 << 2;

/// Bounded per-shard scene prior (`<= 0.45 ln`), applied strictly outside `ext_bonus_sentence_cap`
/// so builtin domain shards with high `freq_score_ln` still separate cleanly by foreground app scene
/// without overpowering learned personal unigrams/bigrams.
pub const SCENE_SHARD_BONUS_LN: f32 = 0.42;

/// Maps a mounted shard's full path or short pack id to its foreground-app scene bitmask.
pub fn scene_mask_for_shard_id(shard_id: &str) -> u8 {
    let norm = shard_id.replace('\\', "/").to_ascii_lowercase();
    let file_name = norm.rsplit('/').next().unwrap_or(norm.as_str());
    let pack = file_name
        .strip_prefix("builtin_")
        .unwrap_or(file_name)
        .strip_suffix(".tnshd1")
        .unwrap_or(file_name.strip_prefix("builtin_").unwrap_or(file_name));
    match pack {
        "daily_colloquial" | "hot_memes_ent" | "film_tv_variety" => SCENE_BIT_CHAT,
        "gov_admin" | "thuocl_law" | "thuocl_caijing" => SCENE_BIT_DOC_FORMAL,
        "thuocl_it" => SCENE_BIT_CODE_TERMINAL,
        _ => 0,
    }
}

#[inline]
pub fn scene_id_to_bit(scene_id: u8) -> u8 {
    match scene_id {
        SCENE_ID_CHAT => SCENE_BIT_CHAT,
        SCENE_ID_DOC_FORMAL => SCENE_BIT_DOC_FORMAL,
        SCENE_ID_CODE_TERMINAL => SCENE_BIT_CODE_TERMINAL,
        _ => 0,
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct MergedLexEntry {
    pub word_id: u32,
    pub text: String,
    pub code: String,
    pub syllable_count: u8,
    pub base_log_prob_ln: f32,
    pub ext_bonus_ln: f32,
    pub scene_bonus_ln: f32,
    pub source_flags: u32,
    pub allowed_flows: u32,
}

const TNDAT1_TEXT_HASH_SEED: u64 = 0x544E_4441_5431_5458_u64;
const EMPTY_SLOT: u32 = u32::MAX;

#[derive(Debug, Clone)]
enum CoreDictStorage {
    Owned(TndatFile),
    Mapped(MmapTndat),
}

impl CoreDictStorage {
    #[inline]
    fn vocab_size(&self) -> u32 {
        match self {
            Self::Owned(f) => f.vocab_size,
            Self::Mapped(m) => m.vocab_size,
        }
    }

    #[inline]
    fn unk_word_id(&self) -> u32 {
        match self {
            Self::Owned(f) => f.unk_word_id,
            Self::Mapped(m) => m.unk_word_id,
        }
    }

    #[inline]
    fn is_empty_dat(&self) -> bool {
        match self {
            Self::Owned(f) => f.dat_base.is_empty(),
            Self::Mapped(m) => m.is_empty_dat(),
        }
    }

    #[inline]
    fn dat_len(&self) -> usize {
        match self {
            Self::Owned(f) => f.dat_base.len(),
            Self::Mapped(m) => m.dat_len(),
        }
    }

    #[inline]
    fn dat_base(&self, idx: usize) -> Option<i32> {
        match self {
            Self::Owned(f) => f.dat_base.get(idx).copied(),
            Self::Mapped(m) => m.dat_base(idx),
        }
    }

    #[inline]
    fn dat_check(&self, idx: usize) -> Option<i32> {
        match self {
            Self::Owned(f) => f.dat_check.get(idx).copied(),
            Self::Mapped(m) => m.dat_check(idx),
        }
    }

    #[inline]
    fn posting_index(&self, idx: usize) -> Option<TndatPostingIndex> {
        match self {
            Self::Owned(f) => f.posting_index.get(idx).cloned(),
            Self::Mapped(m) => m.posting_index(idx),
        }
    }

    #[inline]
    fn posting_word_id(&self, idx: usize) -> Option<u32> {
        match self {
            Self::Owned(f) => f.posting_word_ids.get(idx).copied(),
            Self::Mapped(m) => m.posting_word_id(idx),
        }
    }

    #[inline]
    fn word_entry_count(&self) -> usize {
        match self {
            Self::Owned(f) => f.word_entries.len(),
            Self::Mapped(m) => m.word_entry_count(),
        }
    }

    #[inline]
    fn word_entry_ref(&self, idx: usize) -> Option<TndatWordEntryRef<'_>> {
        match self {
            Self::Owned(f) => f.word_entries.get(idx).map(TndatWordEntryRef::from),
            Self::Mapped(m) => m.word_entry_ref(idx),
        }
    }
}

#[derive(Debug, Clone)]
enum WordIdMap {
    /// Zero-byte identity mapping when `entry[i].word_id == i as u32` for every entry.
    Identity(usize),
    Sparse(HashMap<u32, usize>),
}

impl WordIdMap {
    #[inline]
    fn get(&self, word_id: u32) -> Option<usize> {
        match self {
            Self::Identity(len) => {
                let idx = word_id as usize;
                if idx < *len {
                    Some(idx)
                } else {
                    None
                }
            }
            Self::Sparse(map) => map.get(&word_id).copied(),
        }
    }
}

/// Compact 4-byte-slot open-addressing index pointing directly into `CoreDictStorage` entries.
/// Stores zero duplicate `String`s on the heap.
#[derive(Debug, Clone)]
struct CompactTextIndex {
    slots: Box<[u32]>,
    mask: usize,
}

impl CompactTextIndex {
    fn build(storage: &CoreDictStorage) -> Self {
        let count = storage.word_entry_count();
        let cap = ((count.saturating_mul(10) / 7).saturating_add(8)).next_power_of_two();
        let mask = cap - 1;
        let mut slots = vec![EMPTY_SLOT; cap].into_boxed_slice();
        for idx in 0..count {
            let Some(entry) = storage.word_entry_ref(idx) else {
                continue;
            };
            if entry.syllable_count == 0 {
                continue;
            }
            let hash = xxh3_64_with_seed(entry.text.as_bytes(), TNDAT1_TEXT_HASH_SEED) as usize;
            let mut slot = hash & mask;
            loop {
                let cur = slots[slot];
                if cur == EMPTY_SLOT {
                    slots[slot] = idx as u32;
                    break;
                }
                if let Some(existing) = storage.word_entry_ref(cur as usize) {
                    if existing.text == entry.text {
                        // Preserve first-win semantics identical to HashMap::entry().or_insert()
                        break;
                    }
                }
                slot = (slot + 1) & mask;
            }
        }
        Self { slots, mask }
    }

    #[inline]
    fn get_word_id(&self, storage: &CoreDictStorage, text: &str) -> Option<u32> {
        if self.slots.is_empty() {
            return None;
        }
        let hash = xxh3_64_with_seed(text.as_bytes(), TNDAT1_TEXT_HASH_SEED) as usize;
        let mut slot = hash & self.mask;
        for _ in 0..self.slots.len() {
            let entry_idx = self.slots[slot];
            if entry_idx == EMPTY_SLOT {
                return None;
            }
            if let Some(entry) = storage.word_entry_ref(entry_idx as usize) {
                if entry.text == text {
                    return Some(entry.word_id);
                }
            }
            slot = (slot + 1) & self.mask;
        }
        None
    }
}

/// Byte/file/mmap-backed `TNDAT1` core dictionary with Double-Array Trie transitions.
#[derive(Debug, Clone)]
pub struct CoreDict {
    storage: CoreDictStorage,
    /// Zero-byte identity lookup for dense `0..N` IDs, or sparse `HashMap` fallback.
    word_id_map: WordIdMap,
    /// Compact 4B-slot zero-copy text -> `word_id` lookup.
    text_index: CompactTextIndex,
    /// Root node index in `dat_base` / `dat_check` (0 by spec).
    root_node: usize,
    use_indirect: bool,
}

impl CoreDict {
    pub fn advise_dontneed(&self) {
        if let CoreDictStorage::Mapped(mapped) = &self.storage {
            mapped.advise_dontneed();
        }
    }

    pub fn from_bytes(buf: &[u8]) -> Result<Self, BinaryFormatError> {
        let file = TndatFile::decode(buf)?;
        Ok(Self::from_file(file))
    }

    pub fn from_file(file: TndatFile) -> Self {
        let use_indirect = file.common.flags & 0x01 != 0;
        let storage = CoreDictStorage::Owned(file);
        Self::from_storage(storage, use_indirect)
    }

    pub fn from_mmap(mapped: MmapTndat) -> Self {
        let use_indirect = mapped.use_indirect();
        let storage = CoreDictStorage::Mapped(mapped);
        Self::from_storage(storage, use_indirect)
    }

    fn from_storage(storage: CoreDictStorage, use_indirect: bool) -> Self {
        let count = storage.word_entry_count();
        let mut is_identity = true;
        for idx in 0..count {
            match storage.word_entry_ref(idx) {
                Some(e) if e.word_id == idx as u32 => {}
                _ => {
                    is_identity = false;
                    break;
                }
            }
        }
        let word_id_map = if is_identity {
            WordIdMap::Identity(count)
        } else {
            let mut map = HashMap::with_capacity(count);
            for idx in 0..count {
                if let Some(e) = storage.word_entry_ref(idx) {
                    map.insert(e.word_id, idx);
                }
            }
            WordIdMap::Sparse(map)
        };
        let text_index = CompactTextIndex::build(&storage);
        Self {
            storage,
            word_id_map,
            text_index,
            root_node: 0,
            use_indirect,
        }
    }

    pub fn vocab_size(&self) -> u32 {
        self.storage.vocab_size()
    }

    pub fn unk_word_id(&self) -> u32 {
        self.storage.unk_word_id()
    }

    pub fn root(&self) -> usize {
        self.root_node
    }

    pub fn word_id_for_text(&self, text: &str) -> Option<u32> {
        self.text_index.get_word_id(&self.storage, text)
    }

    pub fn word_entry(&self, word_id: u32) -> Option<TndatWordEntryRef<'_>> {
        let idx = self.word_id_map.get(word_id)?;
        self.storage.word_entry_ref(idx)
    }

    pub fn for_each_word_entry(&self, mut f: impl FnMut(TndatWordEntryRef<'_>)) {
        for idx in 0..self.storage.word_entry_count() {
            if let Some(entry) = self.storage.word_entry_ref(idx) {
                f(entry);
            }
        }
    }

    pub fn active_word_count(&self) -> u32 {
        let mut count = 0u32;
        self.for_each_word_entry(|e| {
            if e.syllable_count > 0 {
                count = count.saturating_add(1);
            }
        });
        count
    }

    #[inline]
    pub fn step(&self, curr: usize, byte_val: u8) -> Option<usize> {
        let base = self.storage.dat_base(curr)?;
        if base < 0 {
            return None;
        }
        let next = (base as i64).checked_add(byte_val as i64)?;
        if next < 0 || next as usize >= self.storage.dat_len() {
            return None;
        }
        let next_idx = next as usize;
        if self.storage.dat_check(next_idx)? == curr as i32 {
            Some(next_idx)
        } else {
            None
        }
    }

    /// Resolves terminal entries at `node`.
    /// Supports both spec conventions:
    /// 1. Direct leaf negative `base[node] = -(posting_idx + 1)`
    /// 2. Terminal edge `term_byte = 0x00` leading to negative `base[term_node]`.
    pub fn terminal_entries(&self, node: usize) -> Vec<TndatWordEntryRef<'_>> {
        let base = match self.storage.dat_base(node) {
            Some(b) => b,
            None => return Vec::new(),
        };
        let posting_idx = if base < 0 {
            let p = (-base).checked_sub(1);
            match p {
                Some(v) if v >= 0 => v as usize,
                _ => return Vec::new(),
            }
        } else if let Some(term_node) = self.step(node, 0x00) {
            match self.storage.dat_base(term_node) {
                Some(tb) if tb < 0 => match (-tb).checked_sub(1) {
                    Some(v) if v >= 0 => v as usize,
                    _ => return Vec::new(),
                },
                _ => return Vec::new(),
            }
        } else {
            return Vec::new();
        };

        let Some(p) = self.storage.posting_index(posting_idx) else {
            return Vec::new();
        };
        let Ok(start) = usize::try_from(p.offset) else {
            return Vec::new();
        };
        let Some(end) = start.checked_add(p.count as usize) else {
            return Vec::new();
        };

        let mut out = Vec::with_capacity(p.count as usize);
        if self.use_indirect {
            for pos in start..end {
                let Some(wid) = self.storage.posting_word_id(pos) else {
                    return Vec::new();
                };
                if let Some(idx) = self.word_id_map.get(wid) {
                    if let Some(entry) = self.storage.word_entry_ref(idx) {
                        out.push(entry);
                    }
                }
            }
        } else {
            for idx in start..end {
                let Some(entry) = self.storage.word_entry_ref(idx) else {
                    return Vec::new();
                };
                out.push(entry);
            }
        }
        out
    }

    pub fn lookup_exact(&self, code: &str) -> Vec<TndatWordEntryRef<'_>> {
        if self.storage.is_empty_dat() {
            return Vec::new();
        }
        let mut node = self.root_node;
        for &b in code.as_bytes() {
            let Some(next) = self.step(node, b) else {
                return Vec::new();
            };
            node = next;
        }
        self.terminal_entries(node)
    }

    /// Builds a real spec-compliant `TndatFile` (with `flags = 1` indirect `posting_word_ids`
    /// and a valid Double-Array Trie using `term_byte = 0x00` terminal leaves) from `(code, entry)` pairs.
    /// Useful for tests and the built-in golden fixture dataset so every decode path uses the real Trie.
    pub fn build_tndat_file(
        special_entries: Vec<TndatWordEntry>,
        lexical_items: Vec<(String, TndatWordEntry)>,
    ) -> TndatFile {
        // Group lexical entries by code.
        let mut by_code: BTreeMap<String, Vec<u32>> = BTreeMap::new();
        let mut word_entries = special_entries;
        for (code, mut entry) in lexical_items {
            if entry.word_id == 0 {
                entry.word_id = word_entries.len() as u32;
            }
            let wid = entry.word_id;
            word_entries.push(entry);
            by_code.entry(code).or_default().push(wid);
        }

        // Build posting_index & posting_word_ids
        let mut posting_index = Vec::with_capacity(by_code.len());
        let mut posting_word_ids = Vec::new();
        let mut code_to_posting: BTreeMap<String, usize> = BTreeMap::new();
        for (code, wids) in &by_code {
            let pidx = posting_index.len();
            let offset = posting_word_ids.len() as u64;
            let count = wids.len() as u32;
            posting_word_ids.extend_from_slice(wids);
            posting_index.push(TndatPostingIndex { offset, count });
            code_to_posting.insert(code.clone(), pidx);
        }

        // Build pointer trie first.
        #[derive(Default)]
        struct TrieNode {
            children: BTreeMap<u8, usize>,
            posting_idx: Option<usize>,
        }
        let mut nodes = vec![TrieNode::default()];
        for (code, &pidx) in &code_to_posting {
            let mut cur = 0usize;
            for &b in code.as_bytes() {
                let next = if let Some(&nxt) = nodes[cur].children.get(&b) {
                    nxt
                } else {
                    let nid = nodes.len();
                    nodes.push(TrieNode::default());
                    nodes[cur].children.insert(b, nid);
                    nid
                };
                cur = next;
            }
            nodes[cur].posting_idx = Some(pidx);
        }

        // Pack into Double-Array Trie (term_byte = 0x00 for terminal entries).
        let mut dat_base: Vec<i32> = vec![0; 64];
        let mut dat_check: Vec<i32> = vec![-1; 64];
        let ensure_cap = |base: &mut Vec<i32>, check: &mut Vec<i32>, idx: usize| {
            if idx >= base.len() {
                let new_len = (idx + 1).next_power_of_two().max(64);
                base.resize(new_len, 0);
                check.resize(new_len, -1);
            }
        };

        let mut stack: Vec<(usize, usize)> = vec![(0, 0)]; // (trie_node_idx, dat_node_idx)
        while let Some((tn, dn)) = stack.pop() {
            let mut edges: Vec<(u8, Option<usize>)> = Vec::new();
            if let Some(pidx) = nodes[tn].posting_idx {
                edges.push((0x00, Some(pidx)));
            }
            for (&b, &child_tn) in &nodes[tn].children {
                edges.push((b, None));
                let _ = child_tn;
            }
            if edges.is_empty() {
                continue;
            }
            // Find smallest base >= 1 such that all (base + b) are free.
            let mut base_val: usize = 1;
            loop {
                let mut ok = true;
                for &(b, _) in &edges {
                    let slot = base_val + b as usize;
                    if slot < dat_check.len() && dat_check[slot] != -1 {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    break;
                }
                base_val += 1;
            }
            ensure_cap(&mut dat_base, &mut dat_check, dn);
            dat_base[dn] = base_val as i32;
            for &(b, maybe_pidx) in &edges {
                let slot = base_val + b as usize;
                ensure_cap(&mut dat_base, &mut dat_check, slot);
                dat_check[slot] = dn as i32;
                if let Some(pidx) = maybe_pidx {
                    dat_base[slot] = -((pidx as i32) + 1);
                } else {
                    let child_tn = nodes[tn].children[&b];
                    stack.push((child_tn, slot));
                }
            }
        }
        // Trim trailing unused capacity while keeping all referenced indices.
        let used_len = dat_check
            .iter()
            .rposition(|&c| c != -1)
            .map(|i| i + 1)
            .unwrap_or(1);
        dat_base.truncate(used_len);
        dat_check.truncate(used_len);
        // Root check=0 sentinel convention
        if !dat_check.is_empty() && dat_check[0] == -1 {
            dat_check[0] = 0;
        }

        // Canonical 410 syllable table.
        let mut syllables = Vec::with_capacity(410);
        for (i, code) in XiaoheTable::global().canonical_codes().iter().enumerate() {
            let bytes = code.as_bytes();
            syllables.push(TndatSyllable {
                syllable_id: (i + 1) as u16,
                code_ascii: [bytes[0], bytes[1]],
            });
        }

        TndatFile {
            common: CommonHeader {
                magic: MAGIC_TNDAT1.to_string(),
                format_version: FORMAT_VERSION_V1,
                header_size: TNDAT1_HEADER_SIZE as u32,
                flags: 1, // indirect posting_word_ids
                payload_size: 0,
                xiaohe_table_sha256: xiaohe_table_sha256(),
            },
            vocab_size: word_entries.len() as u32,
            unk_word_id: 0,
            syllables,
            dat_base,
            dat_check,
            posting_index,
            posting_word_ids,
            word_entries,
        }
    }
}

/// Loaded `TNSHD1` overlay shard (`EXT` / `CONTACTS` / `APPS`).
#[derive(Debug, Clone)]
pub struct OverlayShard {
    pub shard_id: String,
    pub display_name: String,
    pub default_source_flags: u32,
    pub default_allowed_flows: u32,
    pub union_source_flags: u32,
    pub scene_mask: u8,
    pub enabled: bool,
    entries: Vec<TnshdEntry>, // sorted by code ASCII bytes
}

impl OverlayShard {
    pub fn from_bytes(
        shard_id: String,
        display_name: String,
        buf: &[u8],
        override_source_flags: Option<u32>,
        override_allowed_flows: Option<u32>,
    ) -> Result<Self, BinaryFormatError> {
        let file = TnshdFile::decode(buf)?;
        let default_source_flags = override_source_flags.unwrap_or(file.default_source_flags);
        let default_allowed_flows = sanitize_entry_flows(
            default_source_flags,
            override_allowed_flows.unwrap_or(file.default_allowed_flows),
        );
        let mut union_source_flags = 0u32;
        let mut entries = file.entries;
        for e in &mut entries {
            if let Some(sf) = override_source_flags {
                e.source_flags |= sf;
            }
            if let Some(af) = override_allowed_flows {
                e.allowed_flows &= af;
            }
            e.allowed_flows = sanitize_entry_flows(e.source_flags, e.allowed_flows);
            union_source_flags |= e.source_flags;
        }
        entries.sort_by(|a, b| a.code.as_bytes().cmp(b.code.as_bytes()));
        let scene_mask = scene_mask_for_shard_id(&shard_id);
        Ok(Self {
            shard_id,
            display_name,
            default_source_flags,
            default_allowed_flows,
            union_source_flags,
            scene_mask,
            enabled: true,
            entries,
        })
    }

    pub fn from_file(
        shard_id: String,
        display_name: String,
        file: TnshdFile,
    ) -> Self {
        let mut union_source_flags = 0u32;
        let mut entries = file.entries;
        for e in &mut entries {
            e.allowed_flows = sanitize_entry_flows(e.source_flags, e.allowed_flows);
            union_source_flags |= e.source_flags;
        }
        entries.sort_by(|a, b| a.code.as_bytes().cmp(b.code.as_bytes()));
        let scene_mask = scene_mask_for_shard_id(&shard_id);
        Self {
            shard_id,
            display_name,
            default_source_flags: file.default_source_flags,
            default_allowed_flows: sanitize_entry_flows(
                file.default_source_flags,
                file.default_allowed_flows,
            ),
            union_source_flags,
            scene_mask,
            enabled: true,
            entries,
        }
    }

    pub fn entries(&self) -> &[TnshdEntry] {
        &self.entries
    }

    pub fn word_count(&self) -> u32 {
        self.entries.len() as u32
    }

    pub fn lookup_exact(&self, code: &str) -> &[TnshdEntry] {
        let target = code.as_bytes();
        let start = self
            .entries
            .partition_point(|e| e.code.as_bytes() < target);
        let mut end = start;
        while end < self.entries.len() && self.entries[end].code.as_bytes() == target {
            end += 1;
        }
        &self.entries[start..end]
    }

    pub fn has_prefix(&self, prefix: &str) -> bool {
        let p = prefix.as_bytes();
        let pos = self.entries.partition_point(|e| e.code.as_bytes() < p);
        self.entries
            .get(pos)
            .map(|e| e.code.as_bytes().starts_with(p))
            .unwrap_or(false)
    }

    pub fn has_prefix_with_mask(&self, prefix: &str, readable_source_mask: u32) -> bool {
        if (self.union_source_flags & readable_source_mask) == 0 {
            return false;
        }
        let p = prefix.as_bytes();
        let mut pos = self.entries.partition_point(|e| e.code.as_bytes() < p);
        while let Some(e) = self.entries.get(pos) {
            if !e.code.as_bytes().starts_with(p) {
                break;
            }
            if (e.source_flags & readable_source_mask) != 0 {
                return true;
            }
            pos += 1;
        }
        false
    }
}

#[inline]
fn normalized_ext_bonus_for(source_flags: u32, freq_score_ln: f32) -> f32 {
    if (source_flags & (SOURCE_CONTACTS | SOURCE_APPS)) != 0 {
        freq_score_ln.clamp(2.8, 3.5)
    } else {
        freq_score_ln.clamp(0.8, 3.2)
    }
}

/// Unified overlay lookup layer combining `TNDAT1` core dict + `TNSHD1` shards + `TNENW1` English whitelist.
///
/// Memory-compact design: queries sorted `OverlayShard.entries` directly via binary search
/// (`partition_point`) with ZERO duplicated prefix `HashMap<Box<str>, u32>` or duplicated word strings.
#[derive(Debug, Clone)]
pub struct OverlayTrie {
    core: CoreDict,
    shards: Vec<OverlayShard>,
    en_whitelist: Option<TnenwFile>,
    enabled_shard_source_mask: u32,
    active_scene_id: u8,
    scene_version: u64,
}

impl OverlayTrie {
    pub fn new(core: CoreDict, en_whitelist: Option<TnenwFile>) -> Self {
        Self {
            core,
            shards: Vec::new(),
            en_whitelist,
            enabled_shard_source_mask: 0,
            active_scene_id: SCENE_ID_GENERAL,
            scene_version: 0,
        }
    }

    pub fn set_active_scene(&mut self, scene_id: u8) {
        let clamped = if scene_id <= SCENE_ID_CODE_TERMINAL {
            scene_id
        } else {
            SCENE_ID_GENERAL
        };
        if self.active_scene_id != clamped {
            self.active_scene_id = clamped;
            self.scene_version = self.scene_version.wrapping_add(1);
        }
    }

    #[inline]
    pub fn active_scene_id(&self) -> u8 {
        self.active_scene_id
    }

    #[inline]
    pub fn scene_version(&self) -> u64 {
        self.scene_version
    }

    pub fn advise_dontneed(&self) {
        self.core.advise_dontneed();
    }

    fn rebuild_enabled_shard_index(&mut self) {
        let mut mask = 0u32;
        for shard in &self.shards {
            if shard.enabled {
                mask |= shard.union_source_flags;
            }
        }
        self.enabled_shard_source_mask = mask;
    }

    pub fn mount_shard_deferred(&mut self, shard: OverlayShard) {
        self.shards.retain(|s| s.shard_id != shard.shard_id);
        self.shards.push(shard);
    }

    pub fn set_shard_enabled_deferred(&mut self, shard_id: &str, enabled: bool) -> bool {
        if let Some(s) = self.shards.iter_mut().find(|s| s.shard_id == shard_id) {
            s.enabled = enabled;
            true
        } else {
            false
        }
    }

    pub fn finish_batch_shard_changes(&mut self) {
        self.rebuild_enabled_shard_index();
    }

    fn has_shard_prefix(&self, prefix: &str, readable_source_mask: u32) -> bool {
        if (self.enabled_shard_source_mask & readable_source_mask) == 0 {
            return false;
        }
        for shard in &self.shards {
            if shard.enabled && shard.has_prefix_with_mask(prefix, readable_source_mask) {
                return true;
            }
        }
        false
    }

    pub fn core(&self) -> &CoreDict {
        &self.core
    }

    pub fn core_word_id(&self, text: &str) -> Option<u32> {
        self.core.word_id_for_text(text)
    }

    pub fn core_word_entry(&self, word_id: u32) -> Option<TndatWordEntryRef<'_>> {
        self.core.word_entry(word_id)
    }

    pub fn for_each_core_word_entry(&self, f: impl FnMut(TndatWordEntryRef<'_>)) {
        self.core.for_each_word_entry(f);
    }

    /// Scans enabled non-core overlay shards for 3..=4 char words starting with `prefix`,
    /// returning `(suffix, source_flags, allowed_flows, freq_score_ln)` bounded to `limit`.
    pub fn enabled_ext_prefix_continuations(
        &self,
        prefix: &str,
        readable_source_mask: u32,
        limit: usize,
    ) -> Vec<(String, u32, u32, f32)> {
        if prefix.is_empty() || limit == 0 {
            return Vec::new();
        }
        let prefix_chars = prefix.chars().count();
        let mut out: Vec<(String, u32, u32, f32)> = Vec::new();
        let mut scanned = 0usize;
        const MAX_SHARD_SCAN: usize = 25_000;
        for shard in &self.shards {
            if !shard.enabled {
                continue;
            }
            for e in &shard.entries {
                scanned += 1;
                if scanned > MAX_SHARD_SCAN {
                    break;
                }
                if e.source_flags & readable_source_mask == 0 {
                    continue;
                }
                if let Some(suffix) = e.word.strip_prefix(prefix) {
                    if suffix.is_empty() {
                        continue;
                    }
                    let total_chars = prefix_chars + suffix.chars().count();
                    if (3..=4).contains(&total_chars) {
                        out.push((
                            suffix.to_string(),
                            e.source_flags,
                            sanitize_entry_flows(e.source_flags, e.allowed_flows),
                            e.freq_score_ln,
                        ));
                    }
                }
            }
            if scanned > MAX_SHARD_SCAN {
                break;
            }
        }
        out.sort_by(|a, b| b.3.total_cmp(&a.3));
        out.truncate(limit);
        out
    }

    pub fn en_whitelist(&self) -> Option<&TnenwFile> {
        self.en_whitelist.as_ref()
    }

    pub fn mount_shard(&mut self, shard: OverlayShard) {
        self.shards.retain(|s| s.shard_id != shard.shard_id);
        self.shards.push(shard);
        self.rebuild_enabled_shard_index();
    }

    pub fn set_shard_enabled(&mut self, shard_id: &str, enabled: bool) -> bool {
        if let Some(s) = self.shards.iter_mut().find(|s| s.shard_id == shard_id) {
            if s.enabled != enabled {
                s.enabled = enabled;
                self.rebuild_enabled_shard_index();
            }
            true
        } else {
            false
        }
    }

    pub fn unmount_shard(&mut self, shard_id: &str) -> bool {
        let before = self.shards.len();
        self.shards.retain(|s| s.shard_id != shard_id);
        let removed = self.shards.len() < before;
        if removed {
            self.rebuild_enabled_shard_index();
        }
        removed
    }

    pub fn shards(&self) -> &[OverlayShard] {
        &self.shards
    }

    /// Returns true if ANY readable source (core Trie or enabled overlay shard) has a key with `prefix`.
    pub fn has_prefix(&self, prefix: &str, readable_source_mask: u32) -> bool {
        if readable_source_mask & SOURCE_CORE != 0 {
            let mut node = self.core.root();
            let mut ok = true;
            for &b in prefix.as_bytes() {
                if let Some(next) = self.core.step(node, b) {
                    node = next;
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                return true;
            }
        }
        if (self.enabled_shard_source_mask & readable_source_mask) != 0 {
            if prefix.is_empty() {
                return true;
            }
            if self.has_shard_prefix(prefix, readable_source_mask) {
                return true;
            }
        }
        false
    }

    /// Looks up all words matching exact `code` across `TNDAT1` core dict, enabled `TNSHD1` shards,
    /// and optional dynamic user entries. Filters strictly by `readable_source_mask` BEFORE merging
    /// duplicates with `source_flags |=` (union) and `allowed_flows &=` (intersection).
    pub fn lookup_merged(
        &self,
        code: &str,
        readable_source_mask: u32,
        user_words: &[(String, f32, u32, u32)], // (text, ext_bonus_ln, source_flags, allowed_flows)
    ) -> Vec<MergedLexEntry> {
        let active_scene_bit = scene_id_to_bit(self.active_scene_id);
        let mut shard_hits: Vec<(&TnshdEntry, f32)> = Vec::new();
        if (self.enabled_shard_source_mask & readable_source_mask) != 0 {
            for shard in &self.shards {
                if !shard.enabled || (shard.union_source_flags & readable_source_mask) == 0 {
                    continue;
                }
                let scene_bonus = if active_scene_bit != 0 && (shard.scene_mask & active_scene_bit) != 0 {
                    SCENE_SHARD_BONUS_LN
                } else {
                    0.0
                };
                for e in shard.lookup_exact(code) {
                    if (e.source_flags & readable_source_mask) != 0 {
                        shard_hits.push((e, scene_bonus));
                    }
                }
            }
        }
        // Fast path: when no enabled shards match this code and no user words exist,
        // avoid HashMap/BTreeMap and double String cloning even with 10+ shards mounted!
        if shard_hits.is_empty() && user_words.is_empty() {
            if readable_source_mask & SOURCE_CORE == 0 {
                return Vec::new();
            }
            let core_hits = self.core.lookup_exact(code);
            let mut out = Vec::with_capacity(core_hits.len());
            for w in core_hits {
                if w.source_flags & readable_source_mask == 0 {
                    continue;
                }
                out.push(MergedLexEntry {
                    word_id: w.word_id,
                    text: w.text.to_string(),
                    code: code.to_string(),
                    syllable_count: w.syllable_count,
                    base_log_prob_ln: w.base_log_prob_ln,
                    ext_bonus_ln: 0.0,
                    scene_bonus_ln: 0.0,
                    source_flags: w.source_flags,
                    allowed_flows: sanitize_entry_flows(w.source_flags, w.allowed_flows),
                });
            }
            return out;
        }

        let core_hits = if readable_source_mask & SOURCE_CORE != 0 {
            self.core.lookup_exact(code)
        } else {
            Vec::new()
        };
        let cap = core_hits.len() + shard_hits.len() + user_words.len();
        let mut out: Vec<MergedLexEntry> = Vec::with_capacity(cap);
        let mut idx_by_text: HashMap<&str, usize> = HashMap::with_capacity(cap);
        let syl_count = (code.len() / 2) as u8;

        // 1. Core TNDAT1 entries
        for w in core_hits {
            if w.source_flags & readable_source_mask == 0 {
                continue;
            }
            let key = w.text;
            if let Some(&idx) = idx_by_text.get(key) {
                let existing = &mut out[idx];
                let (sf, af) = merge_entry_masks(
                    existing.source_flags,
                    existing.allowed_flows,
                    w.source_flags,
                    w.allowed_flows,
                );
                existing.source_flags = sf;
                existing.allowed_flows = af;
                if existing.word_id == 0 && w.word_id != 0 {
                    existing.word_id = w.word_id;
                    existing.base_log_prob_ln = w.base_log_prob_ln;
                } else if w.word_id != 0 && w.base_log_prob_ln > existing.base_log_prob_ln {
                    existing.base_log_prob_ln = w.base_log_prob_ln;
                }
            } else {
                let idx = out.len();
                idx_by_text.insert(key, idx);
                out.push(MergedLexEntry {
                    word_id: w.word_id,
                    text: w.text.to_string(),
                    code: code.to_string(),
                    syllable_count: w.syllable_count,
                    base_log_prob_ln: w.base_log_prob_ln,
                    ext_bonus_ln: 0.0,
                    scene_bonus_ln: 0.0,
                    source_flags: w.source_flags,
                    allowed_flows: sanitize_entry_flows(w.source_flags, w.allowed_flows),
                });
            }
        }

        // 2. Enabled TNSHD1 shards matching this code (binary search on sorted shard entries)
        for (e, scene_bonus) in shard_hits {
            let core_wid = self.core.word_id_for_text(&e.word).unwrap_or(0);
            let ext_bonus = normalized_ext_bonus_for(e.source_flags, e.freq_score_ln);
            let key = e.word.as_str();
            if let Some(&idx) = idx_by_text.get(key) {
                let existing = &mut out[idx];
                let (sf, af) = merge_entry_masks(
                    existing.source_flags,
                    existing.allowed_flows,
                    e.source_flags,
                    e.allowed_flows,
                );
                existing.source_flags = sf;
                existing.allowed_flows = af;
                if existing.word_id == 0 && core_wid != 0 {
                    existing.word_id = core_wid;
                    existing.base_log_prob_ln = e.freq_score_ln;
                } else if core_wid != 0 && e.freq_score_ln > existing.base_log_prob_ln {
                    existing.base_log_prob_ln = e.freq_score_ln;
                }
                if ext_bonus > existing.ext_bonus_ln {
                    existing.ext_bonus_ln = ext_bonus;
                }
                if scene_bonus > existing.scene_bonus_ln {
                    existing.scene_bonus_ln = scene_bonus;
                }
            } else {
                let idx = out.len();
                idx_by_text.insert(key, idx);
                out.push(MergedLexEntry {
                    word_id: core_wid,
                    text: e.word.clone(),
                    code: code.to_string(),
                    syllable_count: syl_count,
                    base_log_prob_ln: e.freq_score_ln,
                    ext_bonus_ln: ext_bonus,
                    scene_bonus_ln: scene_bonus,
                    source_flags: e.source_flags,
                    allowed_flows: sanitize_entry_flows(e.source_flags, e.allowed_flows),
                });
            }
        }

        // 3. Dynamic user words matching this code
        if readable_source_mask & SOURCE_USER != 0 {
            for (text, ext_bonus, sf, af) in user_words {
                if *sf & readable_source_mask == 0 {
                    continue;
                }
                let key = text.as_str();
                if let Some(&idx) = idx_by_text.get(key) {
                    let existing = &mut out[idx];
                    let (msf, maf) = merge_entry_masks(
                        existing.source_flags,
                        existing.allowed_flows,
                        *sf,
                        *af,
                    );
                    existing.source_flags = msf;
                    existing.allowed_flows = maf;
                    if *ext_bonus > existing.ext_bonus_ln {
                        existing.ext_bonus_ln = *ext_bonus;
                    }
                } else {
                    let core_wid = self.core.word_id_for_text(key).unwrap_or(0);
                    let idx = out.len();
                    idx_by_text.insert(key, idx);
                    out.push(MergedLexEntry {
                        word_id: core_wid,
                        text: text.clone(),
                        code: code.to_string(),
                        syllable_count: syl_count,
                        base_log_prob_ln: 0.0,
                        ext_bonus_ln: *ext_bonus,
                        scene_bonus_ln: 0.0,
                        source_flags: *sf,
                        allowed_flows: sanitize_entry_flows(*sf, *af),
                    });
                }
            }
        }

        out
    }

    /// O(1)-Trie odd-tail initial lookahead: finds all merged entries matching
    /// `prefix_code + initial + valid_c2` (e.g. `ul` + `p` -> `ulpb` "双拼").
    /// Walks the core Double-Array Trie along `prefix_code + initial` ONCE, then steps each
    /// valid final byte `c2` from `XiaoheTable::canonical_codes_for_initial(initial)`.
    pub fn lookup_initial_extensions(
        &self,
        prefix_code: &str,
        initial: char,
        readable_source_mask: u32,
        personal: &dyn crate::decoder::PersonalLookup,
        out: &mut Vec<MergedLexEntry>,
    ) {
        out.clear();
        let lower_init = initial.to_ascii_lowercase();
        let init_syls = crate::xiaohe_table::canonical_codes_for_initial(lower_init);
        if init_syls.is_empty() {
            return;
        }
        let mut init_node = if (readable_source_mask & SOURCE_CORE) != 0 && !self.core.storage.is_empty_dat() {
            let mut node = Some(self.core.root());
            for &b in prefix_code.as_bytes() {
                node = node.and_then(|n| self.core.step(n, b));
                if node.is_none() {
                    break;
                }
            }
            node.and_then(|n| self.core.step(n, lower_init as u8))
        } else {
            None
        };
        let mut prefix_plus_init = String::with_capacity(prefix_code.len() + 2);
        prefix_plus_init.push_str(prefix_code);
        prefix_plus_init.push(lower_init);

        let shard_has_prefix = self.has_shard_prefix(&prefix_plus_init, readable_source_mask);
        let user_has_prefix = (readable_source_mask & SOURCE_USER) != 0
            && personal.has_user_prefix(&prefix_plus_init);

        if init_node.is_none() && !shard_has_prefix && !user_has_prefix {
            return;
        }
        let syl_count = (prefix_code.len() / 2 + 1) as u8;
        let mut idx_by_text: HashMap<String, usize> = HashMap::new();
        let _ = &mut init_node;

        for syl in init_syls {
            let c2 = syl.as_bytes()[1];
            let mut full_code = String::with_capacity(prefix_plus_init.len() + 1);
            full_code.push_str(&prefix_plus_init);
            full_code.push(c2 as char);

            if let Some(inode) = init_node {
                if let Some(leaf) = self.core.step(inode, c2) {
                    for w in self.core.terminal_entries(leaf) {
                        if (w.source_flags & readable_source_mask) == 0 {
                            continue;
                        }
                        if let Some(&idx) = idx_by_text.get(w.text) {
                            let existing = &mut out[idx];
                            let (sf, af) = merge_entry_masks(
                                existing.source_flags,
                                existing.allowed_flows,
                                w.source_flags,
                                w.allowed_flows,
                            );
                            existing.source_flags = sf;
                            existing.allowed_flows = af;
                            if existing.word_id == 0 && w.word_id != 0 {
                                existing.word_id = w.word_id;
                                existing.base_log_prob_ln = w.base_log_prob_ln;
                            } else if w.word_id != 0 && w.base_log_prob_ln > existing.base_log_prob_ln {
                                existing.base_log_prob_ln = w.base_log_prob_ln;
                            }
                        } else {
                            let idx = out.len();
                            idx_by_text.insert(w.text.to_string(), idx);
                            out.push(MergedLexEntry {
                                word_id: w.word_id,
                                text: w.text.to_string(),
                                code: full_code.clone(),
                                syllable_count: w.syllable_count,
                                base_log_prob_ln: w.base_log_prob_ln,
                                ext_bonus_ln: 0.0,
                                scene_bonus_ln: 0.0,
                                source_flags: w.source_flags,
                                allowed_flows: sanitize_entry_flows(w.source_flags, w.allowed_flows),
                            });
                        }
                    }
                }
            }

            if shard_has_prefix {
                let active_scene_bit = scene_id_to_bit(self.active_scene_id);
                for shard in &self.shards {
                    if !shard.enabled || (shard.union_source_flags & readable_source_mask) == 0 {
                        continue;
                    }
                    let scene_bonus = if active_scene_bit != 0 && (shard.scene_mask & active_scene_bit) != 0 {
                        SCENE_SHARD_BONUS_LN
                    } else {
                        0.0
                    };
                    for e in shard.lookup_exact(full_code.as_str()) {
                        if (e.source_flags & readable_source_mask) == 0 {
                            continue;
                        }
                        let core_wid = self.core.word_id_for_text(&e.word).unwrap_or(0);
                        let ext_bonus = normalized_ext_bonus_for(e.source_flags, e.freq_score_ln);
                        if let Some(&idx) = idx_by_text.get(e.word.as_str()) {
                            let existing = &mut out[idx];
                            let (sf, af) = merge_entry_masks(
                                existing.source_flags,
                                existing.allowed_flows,
                                e.source_flags,
                                e.allowed_flows,
                            );
                            existing.source_flags = sf;
                            existing.allowed_flows = af;
                            if existing.word_id == 0 && core_wid != 0 {
                                existing.word_id = core_wid;
                                existing.base_log_prob_ln = e.freq_score_ln;
                            } else if core_wid != 0 && e.freq_score_ln > existing.base_log_prob_ln {
                                existing.base_log_prob_ln = e.freq_score_ln;
                            }
                            if ext_bonus > existing.ext_bonus_ln {
                                existing.ext_bonus_ln = ext_bonus;
                            }
                            if scene_bonus > existing.scene_bonus_ln {
                                existing.scene_bonus_ln = scene_bonus;
                            }
                        } else {
                            let idx = out.len();
                            idx_by_text.insert(e.word.clone(), idx);
                            out.push(MergedLexEntry {
                                word_id: core_wid,
                                text: e.word.clone(),
                                code: full_code.clone(),
                                syllable_count: syl_count,
                                base_log_prob_ln: e.freq_score_ln,
                                ext_bonus_ln: ext_bonus,
                                scene_bonus_ln: scene_bonus,
                                source_flags: e.source_flags,
                                allowed_flows: sanitize_entry_flows(e.source_flags, e.allowed_flows),
                            });
                        }
                    }
                }
            }

            if user_has_prefix {
                for (text, ext_bonus, sf, af) in personal.user_words_for_code(&full_code) {
                    if (sf & readable_source_mask) == 0 {
                        continue;
                    }
                    if let Some(&idx) = idx_by_text.get(text.as_str()) {
                        let existing = &mut out[idx];
                        let (msf, maf) = merge_entry_masks(
                            existing.source_flags,
                            existing.allowed_flows,
                            sf,
                            af,
                        );
                        existing.source_flags = msf;
                        existing.allowed_flows = maf;
                        if ext_bonus > existing.ext_bonus_ln {
                            existing.ext_bonus_ln = ext_bonus;
                        }
                    } else {
                        let core_wid = self.core.word_id_for_text(text.as_str()).unwrap_or(0);
                        let idx = out.len();
                        idx_by_text.insert(text.clone(), idx);
                        out.push(MergedLexEntry {
                            word_id: core_wid,
                            text,
                            code: full_code.clone(),
                            syllable_count: syl_count,
                            base_log_prob_ln: 0.0,
                            ext_bonus_ln: ext_bonus,
                            scene_bonus_ln: 0.0,
                            source_flags: sf,
                            allowed_flows: sanitize_entry_flows(sf, af),
                        });
                    }
                }
            }
        }
    }

    pub fn lookup_en_whitelist(&self, layout: LayoutId, key_seq: &[u8]) -> Vec<&TnenwEntry> {
        self.en_whitelist
            .as_ref()
            .map(|en| en.lookup(layout, key_seq))
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary_format::TnenwFile;
    use crate::engine::{
        FLOW_ALL, FLOW_LOCAL_DECODE, FLOW_OFFLINE_ASR_HOTWORD, SOURCE_CONTACTS, SOURCE_EXT,
    };

    fn special_entries() -> Vec<TndatWordEntry> {
        vec![
            TndatWordEntry { word_id: 0, text: "<unk>".into(), syllable_count: 0, base_log_prob_ln: -10.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_LOCAL_DECODE },
            TndatWordEntry { word_id: 1, text: "<bos>".into(), syllable_count: 0, base_log_prob_ln: 0.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_LOCAL_DECODE },
            TndatWordEntry { word_id: 2, text: "<eos>".into(), syllable_count: 0, base_log_prob_ln: 0.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_LOCAL_DECODE },
        ]
    }

    #[test]
    fn duplicate_merge_union_sources_and_intersects_flows_contacts_local_only() {
        let core_file = CoreDict::build_tndat_file(
            special_entries(),
            vec![(
                "ifmkxr".into(),
                TndatWordEntry {
                    word_id: 3,
                    text: "陈明轩".into(),
                    syllable_count: 3,
                    base_log_prob_ln: -4.0,
                    source_flags: SOURCE_CORE,
                    allowed_flows: FLOW_ALL,
                },
            )],
        );
        let core_bytes = core_file.encode();
        let core = CoreDict::from_bytes(&core_bytes).unwrap();
        let mut overlay = OverlayTrie::new(core, None);

        let contacts_shard = TnshdFile {
            common: CommonHeader {
                magic: "TNSHD1".into(),
                format_version: FORMAT_VERSION_V1,
                header_size: 112,
                flags: 0,
                payload_size: 0,
                xiaohe_table_sha256: xiaohe_table_sha256(),
            },
            shard_id_hash: 0x42,
            default_source_flags: SOURCE_CONTACTS,
            default_allowed_flows: FLOW_LOCAL_DECODE,
            entries: vec![TnshdEntry {
                code: "ifmkxr".into(),
                word: "陈明轩".into(),
                freq_score_ln: 0.5,
                source_flags: SOURCE_CONTACTS,
                // Even if a shard mistakenly tried to grant ALL flows, CONTACTS must stay LOCAL_ONLY!
                allowed_flows: FLOW_ALL,
            }],
        };
        let shd_bytes = contacts_shard.encode().unwrap();
        overlay.mount_shard(
            OverlayShard::from_bytes("contacts".into(), "Contacts".into(), &shd_bytes, None, None).unwrap(),
        );

        let ext_shard = TnshdFile {
            common: CommonHeader {
                magic: "TNSHD1".into(),
                format_version: FORMAT_VERSION_V1,
                header_size: 112,
                flags: 0,
                payload_size: 0,
                xiaohe_table_sha256: xiaohe_table_sha256(),
            },
            shard_id_hash: 0x43,
            default_source_flags: SOURCE_EXT,
            default_allowed_flows: FLOW_LOCAL_DECODE | FLOW_OFFLINE_ASR_HOTWORD,
            entries: vec![TnshdEntry {
                code: "ifmkxr".into(),
                word: "陈明轩".into(),
                freq_score_ln: 0.2,
                source_flags: SOURCE_EXT,
                allowed_flows: FLOW_LOCAL_DECODE | FLOW_OFFLINE_ASR_HOTWORD,
            }],
        };
        overlay.mount_shard(OverlayShard::from_file("ext".into(), "Ext".into(), ext_shard));

        // Full mask: all 3 merge -> source_flags = CORE | CONTACTS | EXT, allowed_flows = LOCAL_DECODE ONLY
        let merged = overlay.lookup_merged("ifmkxr", 0x1F, &[]);
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].source_flags, SOURCE_CORE | SOURCE_CONTACTS | SOURCE_EXT);
        assert_eq!(merged[0].allowed_flows, FLOW_LOCAL_DECODE);
        assert_eq!(merged[0].word_id, 3); // preserved core word_id

        // CORE_ONLY mask: CONTACTS and EXT excluded completely
        let core_only = overlay.lookup_merged("ifmkxr", SOURCE_CORE, &[]);
        assert_eq!(core_only.len(), 1);
        assert_eq!(core_only[0].source_flags, SOURCE_CORE);
        assert_eq!(core_only[0].allowed_flows, FLOW_ALL);
    }

    #[test]
    fn non_adjacent_posting_sections_decode_cleanly() {
        // Build a valid TNDAT1 where posting_word_ids is placed AFTER word_entries (non-adjacent).
        let base_file = CoreDict::build_tndat_file(
            special_entries(),
            vec![(
                "nizd".into(),
                TndatWordEntry {
                    word_id: 3,
                    text: "你在".into(),
                    syllable_count: 2,
                    base_log_prob_ln: -2.0,
                    source_flags: SOURCE_CORE,
                    allowed_flows: FLOW_ALL,
                },
            )],
        );
        let mut buf = base_file.encode();
        // Relocate posting_word_ids bytes to the very end of the file (after string_pool).
        let pid_off = u64::from_le_bytes(buf[0x78..0x80].try_into().unwrap()) as usize;
        let pid_bytes = buf[pid_off..pid_off + 4].to_vec();
        let new_off = (buf.len() + 7) & !7;
        buf.resize(new_off, 0);
        buf.extend_from_slice(&pid_bytes);
        let new_len = (buf.len() + 7) & !7;
        buf.resize(new_len, 0);
        // Update header: payload_size & posting_word_ids_offset
        let payload_size = (buf.len() - TNDAT1_HEADER_SIZE) as u64;
        buf[0x10..0x18].copy_from_slice(&payload_size.to_le_bytes());
        buf[0x78..0x80].copy_from_slice(&(new_off as u64).to_le_bytes());

        let decoded = CoreDict::from_bytes(&buf).unwrap();
        let hits = decoded.lookup_exact("nizd");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].text, "你在");

        // Also test TNENW1 with posting_ids relocated to the end (decoupled from string_pool_offset).
        let en = TnenwFile::build(
            xiaohe_table_sha256(),
            vec![TnenwEntry {
                display: "pdf".into(),
                lower: "pdf".into(),
                freq_prior_ln: -1.0,
                min_key_len: 3,
            }],
        );
        let mut ebuf = en.encode();
        let epid_off = u64::from_le_bytes(ebuf[0x68..0x70].try_into().unwrap()) as usize;
        let epid_bytes = ebuf[epid_off..epid_off + 4].to_vec();
        let enew_off = (ebuf.len() + 7) & !7;
        ebuf.resize(enew_off, 0);
        ebuf.extend_from_slice(&epid_bytes);
        let enew_len = (ebuf.len() + 7) & !7;
        ebuf.resize(enew_len, 0);
        let epayload = (ebuf.len() - 120) as u64;
        ebuf[0x10..0x18].copy_from_slice(&epayload.to_le_bytes());
        ebuf[0x68..0x70].copy_from_slice(&(enew_off as u64).to_le_bytes());

        let decoded_en = TnenwFile::decode(&ebuf).unwrap();
        assert_eq!(decoded_en.lookup(LayoutId::Standard14, &[4, 6, 6]).len(), 1);
    }

    #[test]
    fn app_scene_shard_prior_matches_full_paths_and_zero_drifts_in_general() {
        assert_eq!(
            scene_mask_for_shard_id("/data/user/0/com.typeneo.ime/files/shards/builtin_daily_colloquial.tnshd1"),
            scene_id_to_bit(SCENE_ID_CHAT)
        );
        assert_eq!(
            scene_mask_for_shard_id(r"C:\shards\BUILTIN_GOV_ADMIN.TNSHD1"),
            scene_id_to_bit(SCENE_ID_DOC_FORMAL)
        );
        assert_eq!(
            scene_mask_for_shard_id("builtin_thuocl_it"),
            scene_id_to_bit(SCENE_ID_CODE_TERMINAL)
        );
        assert_eq!(scene_mask_for_shard_id("user_custom_pack.tnshd1"), 0);

        let core_file = CoreDict::build_tndat_file(special_entries(), vec![]);
        let core = CoreDict::from_bytes(&core_file.encode()).unwrap();
        let mut overlay = OverlayTrie::new(core, None);
        let mk_shard = |id: &str, word: &str| {
            OverlayShard::from_file(
                id.to_string(),
                id.to_string(),
                TnshdFile {
                    common: CommonHeader {
                        magic: "TNSHD1".into(),
                        format_version: FORMAT_VERSION_V1,
                        header_size: 112,
                        flags: 0,
                        payload_size: 0,
                        xiaohe_table_sha256: xiaohe_table_sha256(),
                    },
                    shard_id_hash: 0x55,
                    default_source_flags: SOURCE_EXT,
                    default_allowed_flows: FLOW_ALL,
                    entries: vec![TnshdEntry {
                        code: "uuli".into(),
                        word: word.into(),
                        freq_score_ln: 2.8,
                        source_flags: SOURCE_EXT,
                        allowed_flows: FLOW_ALL,
                    }],
                },
            )
        };
        overlay.mount_shard(mk_shard(
            "/data/user/0/com.typeneo.ime/files/shards/builtin_daily_colloquial.tnshd1",
            "顺溜",
        ));
        overlay.mount_shard(mk_shard(
            "/data/user/0/com.typeneo.ime/files/shards/builtin_gov_admin.tnshd1",
            "受理",
        ));

        // Default GENERAL (0) -> zero drift
        assert_eq!(overlay.active_scene_id(), SCENE_ID_GENERAL);
        let v0 = overlay.scene_version();
        let hits0 = overlay.lookup_merged("uuli", SOURCE_CORE | SOURCE_EXT, &[]);
        assert!(hits0.iter().all(|h| h.scene_bonus_ln == 0.0));

        // Setting same scene or out-of-range (normalizes to 0) keeps version stable
        overlay.set_active_scene(99);
        assert_eq!(overlay.active_scene_id(), SCENE_ID_GENERAL);
        assert_eq!(overlay.scene_version(), v0);

        // CHAT (1) -> boosts colloquial shard only & bumps scene_version
        overlay.set_active_scene(SCENE_ID_CHAT);
        assert_eq!(overlay.scene_version(), v0 + 1);
        let hits_chat = overlay.lookup_merged("uuli", SOURCE_CORE | SOURCE_EXT, &[]);
        let chat_w = hits_chat.iter().find(|h| h.text == "顺溜").unwrap();
        let doc_w = hits_chat.iter().find(|h| h.text == "受理").unwrap();
        assert!((chat_w.scene_bonus_ln - SCENE_SHARD_BONUS_LN).abs() < 1e-6);
        assert_eq!(doc_w.scene_bonus_ln, 0.0);

        // DOC_FORMAL (2) -> flips bonus cleanly to office shard
        overlay.set_active_scene(SCENE_ID_DOC_FORMAL);
        assert_eq!(overlay.scene_version(), v0 + 2);
        let hits_doc = overlay.lookup_merged("uuli", SOURCE_CORE | SOURCE_EXT, &[]);
        assert_eq!(hits_doc.iter().find(|h| h.text == "顺溜").unwrap().scene_bonus_ln, 0.0);
        assert!((hits_doc.iter().find(|h| h.text == "受理").unwrap().scene_bonus_ln - SCENE_SHARD_BONUS_LN).abs() < 1e-6);
    }
}
