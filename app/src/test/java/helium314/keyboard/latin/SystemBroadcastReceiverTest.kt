// SPDX-License-Identifier: GPL-3.0-only
package helium314.keyboard.latin

import android.content.Intent
import android.os.Process
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.shadows.ShadowProcess
import kotlin.test.Test
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/** In the test this app is not the current keyboard, so an accepted action ends the process. */
@RunWith(RobolectricTestRunner::class)
class SystemBroadcastReceiverTest {
    private fun killedBy(action: String?): Boolean {
        ShadowProcess.reset()
        SystemBroadcastReceiver().onReceive(RuntimeEnvironment.getApplication(), Intent(action))
        return ShadowProcess.wasKilled(Process.myPid())
    }

    @Test fun unknownActionIsIgnored() {
        assertFalse(killedBy("com.example.SOMETHING"))
        assertFalse(killedBy(null))
    }

    @Test fun systemActionIsStillHandled() = assertTrue(killedBy(Intent.ACTION_LOCKED_BOOT_COMPLETED))
}
