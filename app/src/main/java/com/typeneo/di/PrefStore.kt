package com.typeneo.di

import com.typeneo.contracts.PrefStorePort
import com.typeneo.contracts.TypeNeoPrefs
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.updateAndGet

class InMemoryPrefStore(
    initial: TypeNeoPrefs = TypeNeoPrefs(),
) : PrefStorePort {
    private val state = MutableStateFlow(initial)
    override val prefs: StateFlow<TypeNeoPrefs> = state.asStateFlow()

    override fun update(transform: (TypeNeoPrefs) -> TypeNeoPrefs): TypeNeoPrefs {
        return state.updateAndGet { current ->
            val next = transform(current)
            next.copy(prefRev = current.prefRev + 1L)
        }
    }
}
