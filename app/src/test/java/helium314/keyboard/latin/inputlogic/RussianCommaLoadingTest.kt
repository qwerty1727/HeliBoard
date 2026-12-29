// SPDX-License-Identifier: GPL-3.0-only
package helium314.keyboard.latin.inputlogic

import androidx.test.core.app.ApplicationProvider
import helium314.keyboard.latin.App
import helium314.keyboard.latin.settings.Settings
import helium314.keyboard.latin.utils.prefs
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import java.io.File
import java.io.IOException
import java.io.InputStream
import java.util.concurrent.Callable
import java.util.concurrent.CountDownLatch
import kotlin.test.AfterTest
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

@RunWith(RobolectricTestRunner::class)
class RussianCommaLoadingTest {
    private val good = Callable<InputStream> { File("src/main/assets/ru_commas.bin").inputStream() }
    private val broken = Callable<InputStream> { throw IOException("broken") }

    @BeforeTest @AfterTest fun clean() = RussianCommaAutocorrect.unload()

    @Test fun switchingTheSettingOffUnloadsAtOnce() {
        val prefs = ApplicationProvider.getApplicationContext<App>().prefs()
        RussianCommaAutocorrect.preload(good)!!.join()
        try {
            prefs.edit().putString(Settings.PREF_RUSSIAN_COMMAS, "off").commit()
            Settings.getInstance().onSharedPreferenceChanged(prefs, Settings.PREF_RUSSIAN_COMMAS)
            assertFalse(RussianCommaAutocorrect.isLoaded())
        } finally {
            prefs.edit().remove(Settings.PREF_RUSSIAN_COMMAS).commit()
        }
    }

    @Test fun failedLoadIsRetried() {
        RussianCommaAutocorrect.preload(broken)!!.join()
        val retry = RussianCommaAutocorrect.preload(good)
        assertNotNull(retry)
        retry.join()
        assertTrue(RussianCommaAutocorrect.isLoaded())
    }

    @Test fun retriesAreLimited() {
        repeat(3) { RussianCommaAutocorrect.preload(broken)!!.join() }
        assertNull(RussianCommaAutocorrect.preload(broken))
    }

    @Test fun loadFinishingAfterUnloadIsDropped() {
        val release = CountDownLatch(1)
        val loading = RussianCommaAutocorrect.preload(Callable { release.await(); good.call() })!!
        RussianCommaAutocorrect.unload()
        release.countDown()
        loading.join()
        assertFalse(RussianCommaAutocorrect.isLoaded())
    }
}
