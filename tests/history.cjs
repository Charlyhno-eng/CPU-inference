// Isolate the favorites file and exercise a real resumed native conversation.
const assert = require('node:assert/strict');
const { spawn } = require('node:child_process');
const { once } = require('node:events');
const { mkdtempSync, rmSync } = require('node:fs');
const { tmpdir } = require('node:os');
const { join } = require('node:path');
const { chromium } = require('playwright-core');

async function run() {
    const config = mkdtempSync(join(tmpdir(), 'cpu-history-'));
    const server = spawn(join(__dirname, '../cpu-inference'), ['--no-browser', '--port', '0'], {
        env: { ...process.env, XDG_CONFIG_HOME: config },
        stdio: ['ignore', 'pipe', 'inherit'],
    });
    let browser;
    try {
        const [message] = await once(server.stdout, 'data');
        browser = await chromium.launch({
            executablePath: process.env.CHROME || '/usr/bin/google-chrome',
        });
        const page = await browser.newPage({ viewport: { width: 390, height: 780 } });
        await page.goto(message.toString().trim().split(' ').pop());
        await page.waitForSelector('select:enabled');
        assert.equal(await page.locator('option:not([hidden])').count(), 3);
        assert.equal(await page.inputValue('select'), '');
        assert.ok(await page.isDisabled('#send'));
        await page.selectOption('select', 'lfm');
        await page.waitForSelector('select:enabled');
        await page.click('#favorite');
        await page.waitForSelector('#favorite[aria-pressed=false]:enabled');
        assert.equal(await page.locator('option:not([hidden])').count(), 2);
        await page.click('#favorite');
        await page.waitForSelector('#favorite[aria-pressed=true]:enabled');
        const ask = async (text, n) => {
            await page.fill('textarea', text);
            await page.press('textarea', 'Enter');
            await page.locator('small').nth(n).waitFor();
            await page.waitForSelector('select:enabled', { timeout: 90000 });
            assert.equal(await page.textContent('#notice'), '');
        };
        await ask('Remember my chosen city is Lisbon. Reply only OK.', 0);
        await page.reload();
        await page.waitForSelector('select:enabled');
        await page.click('#panel');
        await page.click('#threads button:first-child');
        await ask('Which city did I choose? Just its name.', 1);
        assert.match(await page.locator('.answer').last().textContent(), /Lisbon/i);
        await page.evaluate(() =>
            renderAnswer(document.querySelector('.answer'), '**bold** <img src=x>'),
        );
        assert.equal(await page.textContent('.answer strong'), 'bold');
        assert.equal(await page.locator('.answer img').count(), 0);
        await page.click('#panel');
        page.once('dialog', (d) => d.accept());
        await page.click('#threads button:last-child');
        await page.reload();
        await page.waitForSelector('select:enabled');
        assert.equal(await page.locator('#threads button').count(), 0);
    } finally {
        if (browser) await browser.close();
        server.kill('SIGINT');
        rmSync(config, { recursive: true, force: true });
    }
}
run().catch((error) => {
    console.error(error);
    process.exitCode = 1;
});
