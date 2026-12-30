// The rules, without anything from SillyTavern, so that they can be tested with `node --test extension/`.

/**
 * Where the kept part of the chat starts. A saved cut is an index plus the text of the first kept message; if messages before
 * it were deleted or hidden, the text is searched for.
 * @returns {number} how many leading messages to leave out
 */
export function findCut(messages, saved) {
    if (!saved?.count) return 0;
    const matches = i => messages[i] !== undefined && fingerprint(messages[i]) === saved.first;
    if (matches(saved.count)) return saved.count;
    for (let distance = 1; distance <= messages.length; ++distance) {
        if (matches(saved.count - distance)) return saved.count - distance;
        if (matches(saved.count + distance)) return saved.count + distance;
    }
    return Math.min(saved.count, Math.max(0, messages.length - 2));  // the message was edited: trust the position
}

export function fingerprint(message) {
    return `${message.name ?? ''}|${message.send_date ?? ''}|${String(message.original_mes ?? message.mes).slice(0, 80)}`;
}

/**
 * How many leading messages to drop so that at least `block` tokens go away. Keeps the last `keep` messages in any case.
 * @param {number[]} sizes tokens per message, starting at the current cut
 */
export function chooseDrop(sizes, block, keep = 6) {
    let dropped = 0, tokens = 0;
    while (dropped < sizes.length - keep && tokens < block) tokens += sizes[dropped++];
    return dropped;
}

/**
 * The prompt for a summary: the last prompt and its reply word for word, then the instruction. SillyTavern would choose the
 * lorebook entries anew for its own prompt, which changes the start and makes the server read the whole chat again.
 * @param {string} sofar last prompt and reply
 * @param {object} instruct SillyTavern's instruct template
 */
export function summaryPrompt(sofar, instruction, instruct) {
    if (!instruct?.enabled) return `${sofar}\n\n${instruction}\n\n`;
    const line = instruct.wrap ? '\n' : '', before = instruct.system_sequence || instruct.input_sequence || '';
    return sofar + (instruct.output_suffix || line) + before + line + instruction + (instruct.system_suffix || instruct.input_suffix || line) + (instruct.output_sequence ?? '') + line;
}

/** The summary without the model's thoughts and without an unfinished last sentence. */
export function cleanSummary(text) {
    const answer = text.replace(/^\s*<\|channel>[\s\S]*?<channel\|>/, '').trim();
    const end = answer.match(/^[\s\S]*[.!?…]["”'’)*\]]*/);
    return end ? end[0] : answer;
}

/** Whether the next exchange might no longer fit. used: tokens of the last prompt and its reply. */
export function isNearlyFull(used, limit, responseTokens) {
    const next = Math.max(1500, 2 * responseTokens);
    return used + next > limit;
}
