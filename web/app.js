const $ = (selector) => document.querySelector(selector);
const input = $('textarea'),
    form = $('form'),
    model = $('select'),
    main = $('main');
const send = $('#send'),
    notice = $('#notice'),
    chat = $('#chat');
let session = crypto.randomUUID(),
    busy = false;

function post(path, data = {}) {
    return fetch('/' + path, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session, ...data }),
    }).then((response) => {
        if (response.status === 409) throw Error('The engine is busy.');
        if (!response.ok) throw Error('Request rejected by the local server.');
        return response;
    });
}

const md = markdownit({ html: false, breaks: true }).disable('image');
md.validateLink = (url) => /^https?:\/\//i.test(url);
const encoder = new TextEncoder();
const storageKey = 'cpu-inference.chats.v1';
let threads = JSON.parse(localStorage.getItem(storageKey) || '[]');
let current = null;

function panel(open) {
    document.body.classList.toggle('panel', open);
    $('aside').inert = !open;
    $('#panel').setAttribute('aria-expanded', String(open));
}
$('#panel').onclick = () => panel($('aside').inert);
$('#close').onclick = () => panel(false);
document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') panel(false);
});
document.addEventListener('click', (e) => {
    if (matchMedia('(max-width:800px)').matches && !e.target.closest('aside,#panel')) panel(false);
});
function drawThreads() {
    $('#threads').replaceChildren();
    for (const thread of threads) {
        const row = document.createElement('div');
        if (thread === current) row.className = 'current';
        const open = document.createElement('button');
        open.textContent = open.title = thread.title;
        open.onclick = () => restore(thread);
        const remove = document.createElement('button');
        remove.title = 'Delete conversation';
        remove.setAttribute('aria-label', 'Delete conversation');
        remove.innerHTML =
            '<svg viewBox="0 0 24 24"><path d="M4 6h16M9 6V3h6v3M6 6l1 15h10l1-15M10 10v7m4-7v7"/></svg>';
        remove.onclick = () => {
            if (!confirm('Delete this conversation?')) return;
            threads = threads.filter((t) => t !== thread);
            if (current === thread) clearChat();
            persist();
        };
        row.append(open, remove);
        $('#threads').append(row);
    }
}
function persist() {
    try {
        localStorage.setItem(storageKey, JSON.stringify(threads));
    } catch {
        notice.textContent = 'History could not be saved. Check browser storage.';
    }
    drawThreads();
}
function renderAnswer(element, raw) {
    const thinking = raw.match(/^\s*<think>([\s\S]*?)(<\/think>|$)/);
    if (!thinking) {
        element.innerHTML = md.render(raw);
        return;
    }
    const open = element.querySelector('details')?.open ? ' open' : '';
    const label = thinking[2] ? 'Reasoning' : 'Thinking…';
    element.innerHTML =
        `<details${open}><summary>${label}</summary>${md.render(thinking[1])}</details>` +
        md.render(raw.slice(thinking[0].length));
}

function restore(thread) {
    clearChat();
    current = thread;
    options(thread.model);
    lockLibrary(false);
    for (const turn of thread.turns) appendTurn(thread.name, turn);
    main.scrollTop = main.scrollHeight;
    drawThreads();
    if (matchMedia('(max-width:800px)').matches) panel(false);
    if (!model.value) notice.textContent = 'Model unavailable. Open its GGUF to continue.';
}
function recent() {
    const items = [];
    let size = 0;
    for (const { user, assistant } of [...(current?.turns || [])].reverse()) {
        size += encoder.encode(JSON.stringify({ user, assistant })).length;
        if (size > 60000) break;
        items.unshift({ user, assistant: assistant.replace(/^\s*<think>[\s\S]*?<\/think>\s*/, '') });
    }
    return items;
}
drawThreads();

function clearChat() {
    current = null;
    drawThreads();
    session = crypto.randomUUID();
    chat.replaceChildren();
    notice.textContent = input.value = '';
    input.style.height = '';
    document.body.classList.add('empty');
    input.focus();
}

async function unload(selected = '') {
    lockLibrary(true);
    try {
        await (await post(selected ? 'prepare' : 'unload', { model: selected })).text();
        options(selected);
        if (!selected || current || chat.childElementCount) clearChat();
    } catch (e) {
        notice.textContent = e.message;
    } finally {
        lockLibrary(false);
    }
}

$('#fresh').onclick = clearChat;
$('#unload').onclick = () => unload();
model.onchange = () => unload(model.value);
input.oninput = () => {
    input.style.height = 'auto';
    input.style.height = input.scrollHeight + 'px';
};
input.onkeydown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
        e.preventDefault();
        if (!busy) form.requestSubmit();
    }
};

function toggle(active) {
    busy = active;
    lockLibrary(active);
    send.disabled = false;
    send.setAttribute('aria-label', active ? 'Stop' : 'Send');
    send.querySelector('path').setAttribute('d', active ? 'M6 6h12v12H6z' : 'M12 20V4m-7 7 7-7 7 7');
}

function append(tag, name, text) {
    const element = document.createElement(tag);
    element.className = name;
    element.textContent = text;
    chat.append(element);
    return element;
}

function appendTurn(name, { user, assistant, stats = 'Thinking…' }) {
    document.body.classList.remove('empty');
    append('div', 'question', user);
    append('strong', '', name);
    const answer = append('div', 'answer', '');
    if (assistant) renderAnswer(answer, assistant);
    return { answer, stats: append('small', '', stats) };
}

function metrics(m, visibleTTFT) {
    if (m.cancelled) return 'Loading cancelled';
    const resources = 'RAM ' + m.ram.toFixed(1) + ' MiB · CPU ' + m.cpu + '%';
    if ('prompt' in m)
        return (
            'Prompt ' + m.prompt + '/' + m.total + ' · ' + m.speed.toFixed(1) + ' tok/s · ' + resources
        );
    return [
        m.rate.toFixed(2) + ' tok/s',
        'TTFT ' + (visibleTTFT ?? m.ttft).toFixed(2) + ' s',
        'Context ' + m.used + '/' + m.context,
        resources,
        m.tokens + ' tokens',
        m.reset && 'Context reset',
        m.status === 1 && 'Token limit reached',
        m.status === 2 && 'Generation stopped',
    ]
        .filter(Boolean)
        .join(' · ');
}

form.onsubmit = async (e) => {
    e.preventDefault();
    notice.textContent = '';
    if (send.disabled || !model.value) return;
    if (busy) {
        try {
            await post('stop');
        } catch (error) {
            notice.textContent = error.message;
        }
        return;
    }
    const question = input.value.trim();
    if (!question) return;
    if (encoder.encode(question).length >= 65536) {
        notice.textContent = 'Message too long (65,535 bytes maximum).';
        return;
    }
    toggle(true);
    input.value = input.style.height = '';
    const name = catalog.find((m) => m.id === model.value).name;
    const { answer, stats } = appendTurn(name, { user: question });
    main.scrollTop = main.scrollHeight;
    const decoder = new TextDecoder();
    const submitted = performance.now();
    let lastPaint = -Infinity, visibleTTFT, painted = 0;
    let raw = '',
        pending = '',
        done = false;
    try {
        const response = await post('chat', { question, model: model.value, history: recent() });
        const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
        while (true) {
            const chunk = await reader.read();
            if (chunk.done) break;
            const lines = (pending + chunk.value).split('\n');
            pending = lines.pop();
            let latest;
            for (const line of lines) {
                const m = JSON.parse(line);
                if (m.error) throw Error(m.error);
                if (m.hex) {
                    const bytes = Uint8Array.from(m.hex.match(/../g), (h) => parseInt(h, 16));
                    raw += decoder.decode(bytes, { stream: true });
                }
                if (visibleTTFT === undefined && raw.trim())
                    visibleTTFT = (performance.now() - submitted) / 1000;
                latest = m;
                done = m.done;
            }
            const now = performance.now();
            // Drain every record, but batch DOM writes and layout reads together.
            if (!latest || (!done && (document.hidden || now - lastPaint < (contended ? 350 : 150)) && answer.hasChildNodes())) continue;
            stats.textContent = !raw && latest.tokens && !done
                ? 'Thinking… · ' + latest.tokens + ' tokens · CPU ' + latest.cpu + '%'
                : metrics(latest, visibleTTFT);
            if (done) raw += decoder.decode();
            if (visibleTTFT !== undefined || done) {
                const bottom = main.scrollHeight - main.clientHeight - main.scrollTop < 80;
                // Keep one text node while streaming. Render Markdown once at completion.
                if (done || /^\s*<think>/.test(raw)) {
                    answer.style.whiteSpace = '';
                    renderAnswer(answer, raw);
                } else {
                    answer.style.whiteSpace = 'pre-wrap';
                    if (!answer.firstChild) answer.append(document.createTextNode(''));
                    answer.firstChild.appendData(raw.slice(painted));
                    painted = raw.length;
                }
                if (bottom) main.scrollTop = main.scrollHeight;
                lastPaint = now;
            }
        }
        if (!done) throw Error('Connection lost.');

        if (raw) {
            current ||= { title: question.slice(0, 90), model: model.value, name, turns: [] };
            current.turns.push({ user: question, assistant: raw, stats: stats.textContent });
            threads = [current, ...threads.filter((t) => t !== current)];
            persist();
        }
    } catch (error) {
        stats.textContent = '';
        notice.textContent = error.message;
        input.value ||= question;
    } finally {
        toggle(false);
        input.focus();
    }
};

let catalog = [];
function lockLibrary(locked) {
    for (const control of document.querySelectorAll('button:not(#panel,#close),select'))
        control.disabled = locked;
    send.disabled = $('#favorite').disabled = locked || !model.value;
    const current = catalog.find((item) => item.id === model.value);
    $('#favorite').title = current?.favorite ? 'Remove from favorites' : 'Add to favorites';
    $('#favorite').setAttribute('aria-pressed', String(!!current?.favorite));
    model.title = current?.path || 'Open a GGUF file';
}

function options(selected) {
    const placeholder = new Option('Select a model', '');
    placeholder.hidden = placeholder.disabled = true;
    model.replaceChildren(placeholder);
    for (const item of catalog) {
        if (!item.favorite && selected !== item.id) continue;
        const option = new Option((item.favorite ? '★  ' : '') + item.name, item.id);
        option.hidden = !item.favorite;
        option.title = item.path;
        model.append(option);
    }
    model.value = catalog.some((m) => m.id === selected) ? selected : '';
}
async function library(action) {
    const previous = model.value;
    lockLibrary(true);
    notice.textContent = '';
    try {
        const data = await (await post(action, { model: previous })).json();
        if (data.error) throw Error(data.error);
        catalog = data.models;
        if (data.selected && data.selected !== previous) await unload(data.selected);
        else options(previous);
    } catch (error) {
        notice.textContent = error.message;
    } finally {
        lockLibrary(false);
    }
}
for (const action of ['browse', 'favorite']) $('#' + action).onclick = () => library(action);
library('models');

let contended = false;
async function monitor(previous) {
    const display = $('#system');
    try {
        const sample = await (await post('resources')).json();
        const elapsed = sample.total - previous?.total;
        const cpu = elapsed > 0
            ? Math.round(100 * (1 - (sample.idle - previous.idle) / elapsed)) : '–';
        const gib = (kb) => (kb / 1048576).toFixed(1);
        display.textContent = `CPU ${cpu}% · RAM ${gib(sample.used)} / ${gib(sample.capacity)} GiB`;
        contended = false;
        if (busy && elapsed > 0 && sample.worker && sample.worker[0] === previous.worker?.[0]) {
            const worker = sample.worker[1] - previous.worker[1];
            const other = (elapsed - (sample.idle - previous.idle) - worker) * sample.cores / elapsed;
            contended = other >= 1;
            if (contended) display.textContent += ` · Other CPU ≈ ${other.toFixed(1)} cores`;
        }
        previous = sample;
    } catch {
        display.textContent = 'CPU – · RAM –';
    }
    setTimeout(monitor, 1000, previous);
}
monitor();

// Draw the two ribbons only when the viewport changes.
function ribbons() {
    const canvas = $('canvas');
    const w = canvas.clientWidth,
        h = canvas.clientHeight;
    if (!w || !h) return;
    const scale = Math.min(2, devicePixelRatio);
    canvas.width = w * scale;
    canvas.height = h * scale;
    const ctx = canvas.getContext('2d');
    ctx.scale(w * scale, h * scale);
    for (let side = 0; side < 2; side++) {
        const color = ctx.createLinearGradient(0, 0, 0.49, 0);
        color.addColorStop(0, side ? '#9683ff52' : '#46e5ff52');
        color.addColorStop(0.52, side ? '#757cff75' : '#54f4e669');
        color.addColorStop(1, '#577aff00');
        ctx.strokeStyle = color;
        ctx.lineWidth = 0.85 / w;
        for (let i = 0; i < 50; i++) {
            const t = i / 49;
            ctx.beginPath();
            ctx.moveTo(-0.04, 0.47 + t * 0.39);
            ctx.bezierCurveTo(0.19, 0.12 + t * 0.9, 0.2, 1.34 - t * 0.86, 0.5, 0.5 + t * 0.22);
            ctx.stroke();
        }
        ctx.translate(1, 0);
        ctx.scale(-1, 1);
    }
}
new ResizeObserver(ribbons).observe($('canvas'));

document.addEventListener('pointermove', (e) => {
    if (!document.body.classList.contains('empty') || e.pointerType !== 'mouse') return;
    const style = $('canvas').style;
    style.setProperty('--mx', (e.clientX / innerWidth - 0.5) * 36 + 'px');
    style.setProperty('--my', (e.clientY / innerHeight - 0.5) * 50 + 'px');
});
