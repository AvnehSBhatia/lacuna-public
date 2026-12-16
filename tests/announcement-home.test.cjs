const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

class Element {
  constructor(tag) { this.tagName = tag; this.children = []; this.handlers = {}; this.textContent = ''; this.hidden = false; }
  append(...children) { this.children.push(...children); }
  addEventListener(name, fn) { this.handlers[name] = fn; }
  click() { if (this.handlers.click) this.handlers.click(); }
  showModal() { this.open = true; }
  close() { this.open = false; }
}

test('opening an announcement shows its details without its audience', async () => {
  const ids = Object.fromEntries(['feed', 'status', 'more', 'orgName', 'research', 'announcementDialog', 'dialogTitle', 'dialogMeta', 'dialogBody', 'dialogClose'].map(id => [id, new Element(id)]));
  const item = {title:'A title', text:'First line\nSecond line', name:'A teacher', at:'2026-01-01T12:00:00Z', cid:'class1', class:'Private class', updated_at:'2026-01-02'};
  const context = {window: {LACUNA_ORG: {name:'Organization', slug:'example'}}, document: {querySelector: s => ids[s.slice(1)], createElement: name => new Element(name)}, fetch: async () => ({ok:true, json: async () => ({announcements:[item], next_cursor:null})}), Date, Number, encodeURIComponent};
  vm.runInNewContext(fs.readFileSync('lacuna/static/announcement-home.js', 'utf8'), context);
  await new Promise(resolve => setImmediate(resolve));
  const article = ids.feed.children[0];
  const trigger = article.children.find(child => child.tagName === 'button');
  assert.ok(trigger, 'announcement must have a keyboard-accessible button');
  assert.doesNotMatch(JSON.stringify(article), /Private class|Everyone in the organization/);
  trigger.click();
  assert.equal(ids.announcementDialog.open, true);
  assert.equal(ids.dialogTitle.textContent, item.title);
  assert.equal(ids.dialogBody.textContent, item.text);
  assert.doesNotMatch(ids.dialogMeta.textContent, /\?/);
  assert.match(ids.dialogMeta.textContent, /A teacher/);
  assert.match(ids.dialogMeta.textContent, /Edited/);
  assert.doesNotMatch(ids.dialogMeta.textContent, /Private class|Everyone in the organization/);
  ids.dialogClose.click();
  assert.equal(ids.announcementDialog.open, false);
});
