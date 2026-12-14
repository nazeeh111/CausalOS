const assert = require('node:assert/strict');
const fs = require('node:fs');
const {chromium} = require('playwright-core');
const axe = require('axe-core');

async function review(browser,width,publicDemo) {
  const page = await browser.newPage({viewport:{width,height:900},reducedMotion:'reduce'});
  const folder='artifacts/screens/'+(publicDemo?'public':'local')+'-'+width;
  const issues=[];
  const get=id=>page.locator('#'+id);
  page.on('pageerror',error=>issues.push(error.message));
  async function runAction(id,expected) {
    await page.locator(`button[data-action="${id}"]`).press('Enter');
    await get('run-intervention').press('Enter');
    await page.waitForFunction(count=>document.querySelector('#history-count').textContent===count,expected);
  }
  try {
    await page.goto(publicDemo?'http://127.0.0.1:8770/':'http://127.0.0.1:8769/');
    await page.locator('#prior-rows .prior-row').first().waitFor();
    assert.equal(await get('rewind-design').isDisabled(),true);
    assert.equal(await get('path-command').textContent(),'causalos replay --seed 42 --steps 0');
    await runAction('a-low','1 experiment');
    const first=await get('prior-rows').innerText();
    assert.match(first,/37\.3%/);
    await runAction('b-probe','2 experiments');
    assert.equal(await get('prior-rows').innerText(),first);
    assert.equal(await get('budget-remaining').textContent(),'9.2');
    await get('rewind-design').press('Enter');
    await page.waitForFunction(()=>document.querySelector('#history-count').textContent==='1 experiment');
    await page.locator('#rewind-design:focus').waitFor();
    assert.equal(await get('history-count').textContent(),'1 experiment');
    assert.equal(await get('budget-remaining').textContent(),'10.0');
    await runAction('y-probe','2 experiments');
    assert.equal(await get('budget-remaining').textContent(),'7.8');
    assert.notEqual(await get('prior-rows').innerText(),first);
    await page.locator('.path-details summary').press('Enter');
    assert.match(await get('path-command').innerText(),/--actions a-low y-probe$/);
    await page.locator('.prior-panel').scrollIntoViewIfNeeded();
    await page.screenshot({path:folder+'.png'});
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),width);
    await page.evaluate(axe.source);
    const violations=await page.evaluate(async()=>{
      const r=await window.axe.run(document.querySelector('#view-experiment'),{
        runOnly:{type:'tag',values:['wcag2a','wcag2aa','wcag21a','wcag21aa','wcag22aa']},
      });
      return r.violations.map(v=>[v.id,v.nodes.map(n=>[n.target,n.failureSummary])]);
    });
    assert.deepEqual(violations,[]);
    const [saved]=await Promise.all([page.waitForEvent('download'),get('export-report').press('Enter')]);
    const html=fs.readFileSync(await saved.path(),'utf8');
    assert.match(html,/prior_sensitivity/);
    assert.match(html,/y-probe/);
    await get('reset-design').press('Enter');
    await page.waitForFunction(()=>document.querySelector('#history-count').textContent==='0 experiments');
    assert.equal(await get('budget-remaining').textContent(),'12.0');
    assert.deepEqual(issues,[]);
    console.log('Visited',folder);
  } catch(e) {
    await page.screenshot({path:folder+'-failure.png',fullPage:true});
    console.error(issues,await get('global-error').textContent());
    throw e;
  } finally { await page.close(); }
}
(async()=>{
  fs.mkdirSync('artifacts/screens',{recursive:true});
  const browser=await chromium.launch({channel:'chrome'});
  try {for(const width of [320,390,768,1440])for(const demo of [true,false])await review(browser,width,demo);}
  finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
