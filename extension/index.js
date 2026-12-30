// Keeps chats longer than the context fast with Lunelight. SillyTavern normally drops the oldest message on every turn once
// the context is full. That changes the start of the prompt each time, so the whole prompt has to be read again each time.
// This extension drops one large block at once, and refreshes a summary at the same moment, right after a reply: the chat is
// still in the server's cache then, and the summary's prompt continues it word for word, so it only costs its own text. The shorter prompt is then read in advance.
import { chooseDrop, cleanSummary, findCut, fingerprint, isNearlyFull, summaryPrompt } from './trim.js';

const KEY = 'lunelight';
const DEFAULTS = {
    enabled: true, block: 16000, summaryTokens: 1000,
    instruction: 'Pause the roleplay. Write a summary of the whole story so far, including everything in the earlier summary, for a writer who cannot see the chat. ' +
        'Cover, in order: what happened, where and when the scene is now, each character\'s state, relationships and feelings, promises, secrets, injuries, items, and unresolved threads. ' +
        'Use names and plain facts, past tense, no dialogue. Write only the summary, at most {{words}} words.',
};
const context = () => SillyTavern.getContext();
const settings = () => (context().extensionSettings[KEY] = { ...DEFAULTS, ...context().extensionSettings[KEY] });
const state = () => context().chatMetadata[KEY];
const isText = () => context().mainApi === 'textgenerationwebui';

let lastPrompt = '';     // the last full prompt sent
let continued = 0;       // characters of the reply that were already part of that prompt
let lastLimit = 0;       // most prompt tokens SillyTavern allows
let sent = [];           // the messages of the last prompt after the cut
let busy = false;

globalThis.lunelightInterceptor = async (chat, contextSize, _abort, type) => {
    if (!settings().enabled || !isText()) return;
    lastLimit = contextSize;
    const cut = findCut(chat, state()?.cut);
    if (cut) chat.splice(0, cut);
    if (type !== 'quiet') continued = type === 'continue' ? context().chat.at(-1)?.mes.length ?? 0 : 0;
    if (type !== 'quiet') sent = chat.map(m => ({ text: `${m.name}: ${m.mes}`, fingerprint: fingerprint(m) }));
};

function showSummary() {
    const c = context(), text = settings().enabled ? state()?.summary : '';
    // 0: after the character card, before the chat
    c.setExtensionPrompt(KEY, text ? `[Summary of earlier events: ${text}]` : '', 0, 0, false, 0);
}

async function refresh(force = false) {
    const c = context(), s = settings(), chatId = c.chatId;
    if (busy || !s.enabled || !isText() || !lastPrompt || !sent.length) return;
    const sofar = lastPrompt + (c.chat.at(-1)?.mes ?? '').slice(continued);
    const responseTokens = c.maxContext - lastLimit;
    const used = await c.getTokenCountAsync(sofar);
    if (!force && !isNearlyFull(used, lastLimit, responseTokens)) return;
    busy = true;
    const notice = toastr.info('The chat is nearly full. Updating the summary, then dropping the oldest messages.', 'Lunelight', { timeOut: 0, extendedTimeOut: 0 });
    try {
        const messages = [...sent];
        const instruction = s.instruction.replace('{{words}}', String(Math.round(s.summaryTokens * 0.7)));
        const fits = used + s.summaryTokens + 400 < c.maxContext;  // otherwise SillyTavern has to shorten the chat for it
        const summary = cleanSummary(fits
            // As a system message, because SillyTavern would put the user's name in front of plain text.
            ? await c.generateRaw({ prompt: [{ role: 'system', content: summaryPrompt(sofar, instruction, c.powerUserSettings.instruct) }], instructOverride: true, responseLength: s.summaryTokens, trimNames: false })
            : await c.generateQuietPrompt({ quietPrompt: instruction, skipWIAN: false, responseLength: s.summaryTokens }));
        if (c.chatId !== context().chatId || chatId !== context().chatId) return;  // another chat was opened meanwhile
        if (summary.length < 100) throw new Error('the summary came back empty');
        const sizes = await Promise.all(messages.map(m => c.getTokenCountAsync(m.text)));
        const drop = chooseDrop(sizes, s.block);
        if (!drop) throw new Error('there is nothing to drop, the character card and lorebooks fill the context');
        const before = state()?.cut?.count ?? 0;
        context().chatMetadata[KEY] = { cut: { count: before + drop, first: messages[drop].fingerprint }, summary };
        await context().saveMetadata();
        showSummary();
        // Reads the new prompt now, so that the next reply starts at once.
        await context().generateQuietPrompt({ quietPrompt: '', skipWIAN: false, responseLength: 1 }).catch(() => {});
        toastr.success(`Dropped ${drop} old messages and updated the summary.`, 'Lunelight');
    } catch (error) {
        console.error('Lunelight', error);
        toastr.error(`Could not trim the chat: ${error.message ?? error}`, 'Lunelight');
    } finally {
        toastr.clear(notice);
        busy = false;
    }
}

function buildPanel() {
    const s = settings();
    const panel = document.createElement('div');
    panel.innerHTML = `
      <div class="inline-drawer">
        <div class="inline-drawer-toggle inline-drawer-header"><b>Lunelight long chats</b><div class="inline-drawer-icon fa-solid fa-circle-chevron-down down"></div></div>
        <div class="inline-drawer-content">
          <label class="checkbox_label"><input type="checkbox" data-key="enabled"> Drop old messages in blocks and keep a summary</label>
          <label>Tokens to drop at once <input class="text_pole" type="number" min="2000" step="1000" data-key="block"></label>
          <label>Summary length in tokens <input class="text_pole" type="number" min="200" step="100" data-key="summaryTokens"></label>
          <label>Summary instruction <textarea class="text_pole" rows="5" data-key="instruction"></textarea></label>
          <label>Summary of this chat <textarea class="text_pole" rows="8" data-summary></textarea></label>
          <div class="flex-container"><button class="menu_button" data-action="now">Summarize and trim now</button><button class="menu_button" data-action="reset">Bring back all messages</button></div>
        </div>
      </div>`;
    document.getElementById('extensions_settings2').append(panel);
    for (const input of panel.querySelectorAll('[data-key]')) {
        const key = input.dataset.key;
        if (input.type === 'checkbox') input.checked = s[key]; else input.value = s[key];
        input.addEventListener('input', () => {
            settings()[key] = input.type === 'checkbox' ? input.checked : input.type === 'number' ? Number(input.value) || DEFAULTS[key] : input.value;
            context().saveSettingsDebounced();
            showSummary();
        });
    }
    const summary = panel.querySelector('[data-summary]');
    summary.addEventListener('change', async () => {
        context().chatMetadata[KEY] = { ...state(), summary: summary.value.trim() };
        await context().saveMetadata();
        showSummary();
    });
    panel.querySelector('[data-action=now]').addEventListener('click', () => refresh(true));
    panel.querySelector('[data-action=reset]').addEventListener('click', async () => {
        delete context().chatMetadata[KEY];
        await context().saveMetadata();
        showSummary();
        summary.value = '';
    });
    return () => { summary.value = state()?.summary ?? ''; };
}

jQuery(() => {
    const { eventSource, event_types: events } = context();
    const showInPanel = buildPanel();
    eventSource.on(events.CHAT_CHANGED, () => { lastPrompt = ''; sent = []; showSummary(); showInPanel(); });
    eventSource.on(events.GENERATE_AFTER_COMBINE_PROMPTS, data => { if (!data.dryRun && !busy) lastPrompt = data.prompt; });
    // Waits a moment, because the send button is still being released when the event fires.
    eventSource.on(events.CHARACTER_MESSAGE_RENDERED, () => setTimeout(() => refresh().then(showInPanel), 500));
    showSummary();
});
