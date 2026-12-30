// SPDX-License-Identifier: GPL-3.0-only
package helium314.keyboard.settings.dialogs

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.input.KeyboardCapitalization
import androidx.compose.ui.unit.dp
import helium314.keyboard.latin.R
import helium314.keyboard.latin.inputlogic.RussianCommaAutocorrect
import kotlinx.coroutines.delay

/** Shows the words the auto-commas keep in memory. They are only shown, never saved. */
@Composable
fun CommaCacheDialog(onDismissRequest: () -> Unit) {
    var words by remember { mutableStateOf(emptyList<String>()) }
    var text by remember { mutableStateOf("") }
    // the keyboard and the settings run on the same thread, so this can simply look again and again
    LaunchedEffect(Unit) {
        while (true) {
            words = RussianCommaAutocorrect.cachedWords().toList()
            delay(300)
        }
    }
    ThreeButtonAlertDialog(
        onDismissRequest = onDismissRequest,
        onConfirmed = { },
        title = { Text(stringResource(R.string.comma_cache)) },
        content = {
            Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                OutlinedTextField(
                    value = text,
                    onValueChange = { text = it },
                    label = { Text(stringResource(R.string.comma_cache_test)) },
                    keyboardOptions = KeyboardOptions(capitalization = KeyboardCapitalization.Sentences),
                    modifier = Modifier.fillMaxWidth()
                )
                if (words.isEmpty()) Text(stringResource(R.string.comma_cache_empty))
                else {
                    Text(stringResource(R.string.comma_cache_count, words.size))
                    Text(words.joinToString(" "))
                }
            }
        },
        scrollContent = true,
        confirmButtonText = null,
        cancelButtonText = stringResource(android.R.string.ok),
        neutralButtonText = stringResource(R.string.comma_cache_clear),
        onNeutral = {
            RussianCommaAutocorrect.clearCache()
            words = emptyList()
        }
    )
}
