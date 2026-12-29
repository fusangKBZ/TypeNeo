package com.typeneo.worker

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class AsrMemoryPressureTest {
    @Test
    fun detectsTightMemoryViaLowMemoryThresholdAndTotalRatio() {
        val gb = 1024L * 1024L * 1024L
        val mb = 1024L * 1024L

        // Plenty of free RAM
        assertFalse(AsrMemoryPressure.isTight(availBytes = 4L * gb, thresholdBytes = 200L * mb, totalBytes = 12L * gb, lowMemory = false))
        // Android lowMemory flag
        assertTrue(AsrMemoryPressure.isTight(availBytes = 4L * gb, thresholdBytes = 200L * mb, totalBytes = 12L * gb, lowMemory = true))
        // Below 2x threshold
        assertTrue(AsrMemoryPressure.isTight(availBytes = 399L * mb, thresholdBytes = 200L * mb, totalBytes = 12L * gb, lowMemory = false))
        // At 2x threshold (not strictly below)
        assertFalse(AsrMemoryPressure.isTight(availBytes = 4L * gb, thresholdBytes = 2L * gb, totalBytes = 12L * gb, lowMemory = false))
        // Below 1/8 of total RAM
        assertTrue(AsrMemoryPressure.isTight(availBytes = 1L * gb, thresholdBytes = 100L * mb, totalBytes = 12L * gb, lowMemory = false))
        // Zero threshold / zero total handled cleanly
        assertFalse(AsrMemoryPressure.isTight(availBytes = 500L * mb, thresholdBytes = 0L, totalBytes = 0L, lowMemory = false))
        // Overflow guard when thresholdBytes is huge
        assertTrue(AsrMemoryPressure.isTight(availBytes = 1L, thresholdBytes = Long.MAX_VALUE, totalBytes = 0L, lowMemory = false))
        assertTrue(AsrMemoryPressure.isTight(availBytes = Long.MAX_VALUE / 2L, thresholdBytes = Long.MAX_VALUE / 2L, totalBytes = 0L, lowMemory = false))
        assertFalse(AsrMemoryPressure.isTight(availBytes = Long.MAX_VALUE, thresholdBytes = Long.MAX_VALUE / 2L, totalBytes = 0L, lowMemory = false))
    }
}
