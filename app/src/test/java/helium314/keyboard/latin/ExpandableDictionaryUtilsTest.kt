// SPDX-License-Identifier: GPL-3.0-only
package helium314.keyboard.latin

import androidx.test.core.app.ApplicationProvider
import helium314.keyboard.latin.dictionary.ExpandableDictionaryUtils
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import java.io.File
import java.util.concurrent.ConcurrentLinkedQueue
import kotlin.concurrent.thread
import kotlin.test.Test
import kotlin.test.assertFalse
import kotlin.test.assertTrue

@RunWith(RobolectricTestRunner::class)
class ExpandableDictionaryUtilsTest {
    @Test fun startupScanKeepsEarlierInvalidation() {
        val context = ApplicationProvider.getApplicationContext<App>()
        File(context.filesDir, "stale_ru.dict").mkdirs()
        File(context.filesDir, "fresh_ru.dict").mkdirs()
        ExpandableDictionaryUtils.setNeedsUpdate("stale_")
        ExpandableDictionaryUtils.initUpToDateDicts(context)
        assertFalse(ExpandableDictionaryUtils.isUpToDate("stale_ru"))
        assertTrue(ExpandableDictionaryUtils.isUpToDate("fresh_ru"))
    }

    @Test fun initAndInvalidationCanRunInParallel() {
        val context = ApplicationProvider.getApplicationContext<App>()
        repeat(100) { File(context.filesDir, "main_$it.dict").mkdirs() }
        val failures = ConcurrentLinkedQueue<Throwable>()
        (0 until 4).map { i ->
            thread {
                runCatching {
                    repeat(100) {
                        if (i % 2 == 0) ExpandableDictionaryUtils.initUpToDateDicts(context)
                        else ExpandableDictionaryUtils.setNeedsUpdate("main_")
                    }
                }.onFailure { failures.add(it) }
            }
        }.forEach { it.join() }
        assertTrue(failures.isEmpty(), failures.joinToString())
    }
}
