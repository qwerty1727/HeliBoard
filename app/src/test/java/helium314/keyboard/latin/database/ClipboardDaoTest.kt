// SPDX-License-Identifier: GPL-3.0-only
package helium314.keyboard.latin.database

import androidx.test.core.app.ApplicationProvider
import helium314.keyboard.latin.App
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import kotlin.test.Test
import kotlin.test.assertEquals

@RunWith(RobolectricTestRunner::class)
class ClipboardDaoTest {
    @Test
    fun clearNotifiesListenerWithTheNumberOfRemovedClips() {
        val context = ApplicationProvider.getApplicationContext<App>()
        val dao = requireNotNull(ClipboardDao.getInstance(context))

        dao.listener = null
        dao.clear()
        dao.addClip(System.currentTimeMillis(), false, "clipboard-test-one")
        dao.addClip(System.currentTimeMillis() + 1, false, "clipboard-test-two")

        var removedPosition = -1
        var removedCount = -1
        dao.listener = object : ClipboardDao.Listener {
            override fun onClipInserted(position: Int) = Unit
            override fun onClipsRemoved(position: Int, count: Int) {
                removedPosition = position
                removedCount = count
            }
            override fun onClipMoved(oldPosition: Int, newPosition: Int) = Unit
        }

        try {
            dao.clear()
            assertEquals(0, removedPosition)
            assertEquals(2, removedCount)
            assertEquals(0, dao.count())
        } finally {
            dao.listener = null
        }
    }
}
