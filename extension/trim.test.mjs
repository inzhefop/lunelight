import assert from 'node:assert/strict';
import test from 'node:test';
import { chooseDrop, cleanSummary, findCut, fingerprint, isNearlyFull, summaryPrompt } from './trim.js';

const chat = Array.from({ length: 40 }, (_, i) => ({ name: i % 2 ? 'A' : 'B', send_date: i, mes: `message ${i}` }));

test('the cut follows its message when earlier ones are deleted', () => {
    const saved = { count: 20, first: fingerprint(chat[20]) };
    assert.equal(findCut(chat, saved), 20);
    assert.equal(findCut(chat.filter((_, i) => i !== 3 && i !== 4), saved), 18);
    assert.equal(findCut(chat, undefined), 0);
    assert.equal(findCut(chat, { count: 20, first: 'edited' }), 20);
    assert.equal(findCut(chat.slice(0, 5), saved), 3);
});

test('a cut reached once stays put while the chat grows', () => {
    const saved = { count: 20, first: fingerprint(chat[20]) };
    for (let n = 25; n <= 40; ++n) assert.equal(findCut(chat.slice(0, n), saved), 20);
});

test('drops whole blocks and always keeps the newest messages', () => {
    assert.equal(chooseDrop(Array(100).fill(400), 16000), 40);
    assert.equal(chooseDrop(Array(10).fill(400), 16000), 4);
    assert.equal(chooseDrop([1, 2, 3], 16000), 0);
});

test('notices a full context before the next reply is cut off', () => {
    assert.equal(isNearlyFull(50000, 64000, 500), false);
    assert.equal(isNearlyFull(63000, 64000, 500), true);
});

test('the summary prompt continues the last prompt word for word', () => {
    const gemma = { enabled: true, wrap: false, system_sequence: '<|turn>system\n', system_suffix: '<turn|>\n', output_sequence: '<|turn>model\n', output_suffix: '<turn|>\n' };
    assert.equal(summaryPrompt('chat', 'Summarize.', gemma), 'chat<turn|>\n<|turn>system\nSummarize.<turn|>\n<|turn>model\n');
    assert.equal(summaryPrompt('chat', 'Summarize.', { enabled: false }), 'chat\n\nSummarize.\n\n');
});

test('a summary loses thoughts and an unfinished sentence', () => {
    assert.equal(cleanSummary('<|channel>thought\nhm.<channel|>He left. She said "stay." Then th'), 'He left. She said "stay."');
    assert.equal(cleanSummary('no end'), 'no end');
});
