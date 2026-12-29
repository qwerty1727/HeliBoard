// SPDX-License-Identifier: GPL-3.0-only
package helium314.keyboard.latin.dictionary

import android.content.Context
import helium314.keyboard.latin.define.DebugFlags
import helium314.keyboard.latin.dictionary.contacts.ContactsBinaryDictionary
import helium314.keyboard.latin.dictionary.history.UserHistoryDictionary
import helium314.keyboard.latin.settings.Defaults
import helium314.keyboard.latin.settings.Settings
import helium314.keyboard.latin.utils.Log
import helium314.keyboard.latin.utils.prefs

import java.util.Collections
import java.util.concurrent.ConcurrentHashMap

object ExpandableDictionaryUtils {
    // read and changed by the startup coroutine, dictionary loading and content observers
    private val upToDateDicts: MutableSet<String> = Collections.newSetFromMap(ConcurrentHashMap())

    // types invalidated since process start, the startup scan must not mark their files as up to date again
    private val invalidatedTypes: MutableSet<String> = Collections.newSetFromMap(ConcurrentHashMap())

    /** fill with dicts from file system, so we don't recreate on app start (misses changes that were made while different keyboard were active) */
    fun initUpToDateDicts(context: Context) {
        // listFiles() returns null while the storage is still locked after a reboot
        val files = context.filesDir.listFiles {
            it.isDirectory && it.name.endsWith(".dict") && !it.name.startsWith(UserHistoryDictionary.NAME)
        } ?: return
        val prefs = context.prefs() // SettingsValues not initialized at this point on app start
        if (!prefs.getBoolean(Settings.PREF_USE_CONTACTS, Defaults.PREF_USE_CONTACTS))
            files.forEach { if (it.name.startsWith(ContactsBinaryDictionary.NAME)) it.deleteRecursively() }
        if (!prefs.getBoolean(Settings.PREF_KEY_USE_PERSONALIZED_DICTS, Defaults.PREF_KEY_USE_PERSONALIZED_DICTS))
            files.forEach { if (it.name.startsWith(UserBinaryDictionary.NAME)) it.deleteRecursively() }
        if (!prefs.getBoolean(Settings.PREF_USE_APPS, Defaults.PREF_USE_APPS))
            files.forEach { if (it.name.startsWith(AppsBinaryDictionary.NAME)) it.deleteRecursively() }
        markFound(files.map { it.nameWithoutExtension })
    }

    @Synchronized
    private fun markFound(names: List<String>) {
        upToDateDicts.addAll(names.filterNot { name -> invalidatedTypes.any { name.startsWith(it) } })
    }

    internal fun isUpToDate(dictName: String) = dictName in upToDateDicts

    @JvmStatic
    fun setHasUpdated(dict: ExpandableBinaryDictionary) {
        if (dict !is UserHistoryDictionary)
            upToDateDicts.add(dict.dictName)
    }

    @JvmStatic
    fun needsUpdate(dict: ExpandableBinaryDictionary) = dict !is UserHistoryDictionary && !upToDateDicts.contains(dict.dictName)

    @Synchronized
    fun setNeedsUpdate(typeName: String) {
        if (DebugFlags.DEBUG_ENABLED)
            Log.d("ExpandableDictionaryUtils", "Dictionary \"$typeName\" needs update")
        invalidatedTypes.add(typeName)
        upToDateDicts.removeAll { it.startsWith(typeName) }
    }
}
