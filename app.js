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

function clearChat() {
    session = crypto.randomUUID();
    chat.replaceChildren();
    notice.textContent = input.value = '';
    input.style.height = '';
    document.body.classList.add('empty');
    $('#intro').hidden = false;
    input.focus();
}

async function unload() {
    lockLibrary(true);
    try {
        await (await post('unload')).text();
        clearChat();
    } catch (e) {
        notice.textContent = e.message;
    } finally {
        lockLibrary(false);
    }
}

$('#fresh').onclick = clearChat;
$('#unload').onclick = model.onchange = unload;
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

function metrics(m) {
    if (m.cancelled) return 'Loading cancelled';
    const resources = 'RAM ' + m.ram.toFixed(1) + ' MiB · CPU ' + m.cpu + '%';
    if ('prompt' in m)
        return (
            'Prompt ' + m.prompt + '/' + m.total + ' · ' + m.speed.toFixed(1) + ' tok/s · ' + resources
        );
    return [
        m.rate.toFixed(2) + ' tok/s',
        'TTFT ' + m.ttft.toFixed(2) + ' s',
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
    if (new TextEncoder().encode(question).length >= 65536) {
        notice.textContent = 'Message too long (65,535 bytes maximum).';
        return;
    }
    toggle(true);
    input.value = input.style.height = '';
    document.body.classList.remove('empty');
    $('#intro').hidden = true;
    append('div', 'question', question);
    append('strong', '', model.selectedOptions[0].textContent.split(' · ')[0]);
    const answer = append('div', 'answer', '');
    const stats = append('small', '', 'Thinking…');
    main.scrollTop = main.scrollHeight;
    const decoder = new TextDecoder();
    let pending = '',
        done = false;
    try {
        const response = await post('chat', { question, model: model.value });
        const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
        while (true) {
            const chunk = await reader.read();
            if (chunk.done) break;
            const lines = (pending + chunk.value).split('\n');
            pending = lines.pop();
            const bottom = main.scrollHeight - main.clientHeight - main.scrollTop < 80;
            for (const line of lines) {
                const m = JSON.parse(line);
                if (m.error) throw Error(m.error);
                if (m.hex) {
                    const bytes = Uint8Array.from(m.hex.match(/../g), (h) => parseInt(h, 16));
                    answer.append(decoder.decode(bytes, { stream: true }));
                }
                stats.textContent = metrics(m);
                done = m.done;
            }
            if (bottom) main.scrollTop = main.scrollHeight;
        }
        if (!done) throw Error('Connection lost.');
        answer.append(decoder.decode());
        answer.normalize();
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
    for (const control of document.querySelectorAll('button,select')) control.disabled = locked;
    send.disabled = $('#favorite').disabled = model.disabled = locked || !model.value;
    const current = catalog.find((item) => item.id === model.value);
    $('#remove').hidden = !current?.custom;
    $('#favorite').setAttribute('aria-pressed', String(!!current?.favorite));
    model.title = current?.path || 'Open a GGUF file';
}

async function library(action) {
    const previous = model.value;
    lockLibrary(true);
    notice.textContent = '';
    try {
        const data = await (await post(action, { model: previous })).json();
        if (data.error) throw Error(data.error);
        catalog = data.models;
        model.replaceChildren();
        for (const favorite of [true, false]) {
            const group = document.createElement('optgroup');
            group.label = favorite ? 'Favorites' : 'Models';
            for (const item of catalog.filter((m) => m.favorite === favorite)) {
                const option = new Option(item.name, item.id);
                option.title = item.path;
                group.append(option);
            }
            if (group.children.length) model.append(group);
        }
        if (!catalog.length) model.add(new Option('Open a GGUF file', ''));
        if (data.selected) model.value = data.selected;
        else if (catalog.some((item) => item.id === previous)) model.value = previous;
        if (action !== 'models' && model.value !== previous) await unload();
    } catch (error) {
        notice.textContent = error.message;
    } finally {
        lockLibrary(false);
    }
}
for (const action of ['browse', 'favorite', 'remove']) $('#' + action).onclick = () => library(action);
library('models');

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
