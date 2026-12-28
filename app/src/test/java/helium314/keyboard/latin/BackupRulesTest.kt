// SPDX-License-Identifier: GPL-3.0-only
package helium314.keyboard.latin

import android.content.pm.ApplicationInfo
import androidx.test.core.app.ApplicationProvider
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import kotlin.test.Test
import kotlin.test.assertEquals

@RunWith(RobolectricTestRunner::class)
class BackupRulesTest {
    @Test fun androidBackupIsOff() {
        val context = ApplicationProvider.getApplicationContext<App>()
        assertEquals(0, context.applicationInfo.flags and ApplicationInfo.FLAG_ALLOW_BACKUP)
    }
}
