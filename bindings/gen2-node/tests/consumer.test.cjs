const assert = require('node:assert/strict')
const { test } = require('node:test')
const { getEventListeners } = require('node:events')
const { execFileSync } = require('node:child_process')
const { createHash } = require('node:crypto')
const { mkdtempSync, writeFileSync, rmSync } = require('node:fs')
const { tmpdir } = require('node:os')
const { join } = require('node:path')
const { setTimeout: delay } = require('node:timers/promises')
const { open, Gen2Error } = require('gen2-node')

const { PIO_TEST_MODEL: small, PIO_TEST_SECOND_MODEL: large } = process.env

async function conversation(t, source, options) {
  const chat = await open(source, options)
  t.after(() => chat.close())
  return chat
}

async function collect(stream) {
  let text = ''
  for await (const chunk of stream) {
    assert.equal(typeof chunk, 'string')
    text += chunk
  }
  return text
}

function status(code) {
  return e => e instanceof Gen2Error && e.code === code
}

test('invalid paths, catalog fields and numbers cannot wrap or truncate', async t => {
  for (const source of ['', 'bad\ud800path', 'bad\0path', { models: [] }, { models: [{ id: 'x', path: 'x' }], cpu: 1 }]) {
    await assert.rejects(open(source).then(chat => chat.close()))
  }
  await assert.rejects(open('missing', { library: '/missing/gen2.so' }))
  for (const options of [{ budgetMb: -1 }, { budgetMb: 2 ** 53 }, { context: 1.5 }, { context: 2 ** 32 + 1 }]) {
    await assert.rejects(open('missing', options))
  }
  const chat = await conversation(t, 'missing')
  for (const sample of [{ memory: 5 }, { thermal: 2 ** 32 }, { foreground: 2 }]) {
    await assert.rejects(chat.signals(sample))
  }
  await chat.signals({ memory: 1, thermal: 1, foreground: true })
  assert.equal(await chat.cancel(), false)
})

test('the loader checks the ABI and all required symbols before opening a handle', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'gen2-abi-'))
  t.after(() => rmSync(dir, { recursive: true, force: true }))
  for (const [version, message] of [[2, /Expected Gen2 ABI v1/], [1, /Missing gen2_v1_open/]]) {
    const library = join(dir, `incomplete-${version}.so`)
    execFileSync(process.env.CC || 'cc', [
      '-x', 'c', '-fPIC', process.platform === 'darwin' ? '-dynamiclib' : '-shared', '-o', library, '-'
    ], { input: `unsigned gen2_abi_version(void) { return ${version}; }\n` })
    await assert.rejects(open('missing', { library }), { code: -3, message })
  }
})

test('greedy and lookup options are validated before submission', async t => {
  const chat = await conversation(t, 'missing')
  for (const options of [{ greedy: 1 }, { greedy: null }, { lookupBlockUs: 1 },
    { greedy: false, lookupBlockUs: 1 }]) {
    await assert.rejects(collect(chat.stream('invalid', options)), TypeError)
  }
  for (const lookupBlockUs of [null, true, '1', NaN, Infinity, 0, -1, 1.5, 2 ** 32]) {
    await assert.rejects(collect(chat.stream('invalid', { greedy: true, lookupBlockUs })), RangeError)
  }
  await assert.rejects(collect(chat.stream('unloaded', { greedy: true })), status(5))
  assert.equal(await chat.report(), null)
})

test('v1 libraries without greedy support still handle default streams', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'gen2-legacy-'))
  t.after(() => rmSync(dir, { recursive: true, force: true }))
  const library = join(dir, 'legacy.so')
  execFileSync(process.env.CC || 'cc', [
    '-x', 'c', '-fPIC', process.platform === 'darwin' ? '-dynamiclib' : '-shared', '-o', library, '-'
  ], { input: `
    #include <stdint.h>
    typedef struct { int32_t code; uint64_t value; } result;
    unsigned gen2_abi_version(void) { return 1; }
    result gen2_v1_open(const char *p, uint64_t b, uint32_t c) { return (result){0, 1}; }
    result gen2_v1_close(uint64_t h) { return (result){0, 0}; }
    result gen2_v1_start(uint64_t h, const char *p, uint32_t n) { return (result){5, 0}; }
    #define STUB(name) void gen2_v1_##name(void) {}
    STUB(open_catalog) STUB(explain) STUB(load) STUB(load_report) STUB(signals)
    STUB(report) STUB(explain_analyze) STUB(poll) STUB(cancel) STUB(error)
  ` })
  const chat = await conversation(t, 'missing', { library })
  for (const options of [{ greedy: true }, { greedy: true, lookupBlockUs: 1 }]) {
    await assert.rejects(collect(chat.stream('unsupported', options)), { code: -3, message: /greedy/ })
  }
  await assert.rejects(collect(chat.stream('unloaded')), status(5))
})

test('catalog serialization cannot silently discard a constraint', async () => {
  const models = [{ id: 'a', path: 'missing' }]
  for (const field of [
    { completion_target_ms: 1.5 },
    { models: [{ ...models[0], cold_costs: { first_visible_us: 20, per_token_us: 0.5 } }] },
    { min_quality: NaN }, { min_quality: Object(NaN) }, { min_quality: new Date(NaN) },
    { gpu_layers: Infinity }, { unknown: undefined }, { models: [{ ...models[0], quality: Object(NaN) }] }
  ]) {
    await assert.rejects(open({ models, ...field }).then(chat => chat.close()), TypeError)
  }
})

test('the catalog rejects invalid prompt policies', async () => {
  const models = [{ id: 'local', path: 'missing' }]
  for (const prefill_policy of [null, 'FirstText', { first_text: null }, 1]) {
    await assert.rejects(open({ models, prefill_policy }), status(-1))
  }
})

test('a CPU catalog reports why Metal graph checkpoints did not run', { skip: !small }, async t => {
  const chat = await conversation(t, {
    models: [{ id: 'local', path: small }],
    gpu_layers: 0,
    prefill_policy: 'graph_checkpoints'
  })
  await chat.load()
  await collect(chat.stream('Name a city.', { tokens: 4, greedy: true }))
  const { schedule, prefill } = await chat.explainAnalyze()
  assert.equal(schedule.prefill_fallback ?? prefill?.fallback, 'Unsupported')
})

test('power saving overrides a request for earlier text', { skip: !small }, async t => {
  const chat = await conversation(t, {
    models: [{ id: 'local', path: small }],
    prefill_policy: 'first_text'
  })
  await chat.load()
  for (const powerSaving of [false, true]) {
    await chat.signals({ powerSaving })
    await collect(chat.stream('Name a city.', { tokens: 4, greedy: true }))
    const { schedule } = await chat.explainAnalyze()
    assert.equal(schedule.prefill_policy, powerSaving ? 'Responsive' : 'FirstText')
  }
})

test('invalid duration targets and cold costs fail at open', async () => {
  const model = { id: 'a', path: 'missing' }
  const costs = { first_visible_us: 20, per_token_us: 5 }
  for (const fields of [
    { expected_output_tokens: null }, { expected_output_tokens: 2 ** 32 },
    { first_visible_target_ms: -1 },
    { completion_target_ms: null }, { first_visible_target_ms: null }
  ]) {
    await assert.rejects(open({ models: [model], ...fields }), status(-1))
  }
  for (const cold_costs of [
    null, [20, 5], { first_visible_us: 20 }, { ...costs, typo: 1 },
    { ...costs, first_visible_us: -1 },
    { ...costs, energy_microjoules: null }
  ]) {
    await assert.rejects(open({ models: [{ ...model, cold_costs }] }), status(-1))
  }
})

test('duration targets survive a preview without eligible models', async t => {
  const chat = await conversation(t, {
    models: [{ id: 'a', path: 'missing', cold_costs: { first_visible_us: 20, per_token_us: 5 } }],
    expected_output_tokens: 10, first_visible_target_ms: 15, completion_target_ms: 1250
  })
  const plan = await chat.explain()
  assert.equal(plan.requirements.expected_output_tokens, 10)
  assert.deepEqual(plan.requirements.first_visible_target, { secs: 0, nanos: 15_000_000 })
  assert.deepEqual(plan.completion, { target: { secs: 1, nanos: 250_000_000 }, estimates: {} })
})

test('context timings stay with the measured window', { skip: !small }, async t => {
  const cold_costs = { first_visible_us: 12_000, per_token_us: 500 }
  const model = { id: 'a', path: small, quality_by_context: [
    { context: 2048, score: 94, cold_costs }, { context: 4096, score: 95 }
  ] }
  const catalog = { models: [model], expected_output_tokens: 5, completion_target_ms: 50 }
  const measured = await conversation(t, catalog, { context: 2048 })
  const other = await conversation(t, catalog, { context: 4096 })
  assert.deepEqual((await measured.explain()).completion.estimates.a,
    { Linear: { secs: 0, nanos: 14_000_000 } })
  assert.equal((await other.explain()).completion.estimates.a, 'Unknown')
  await assert.rejects(open({ models: [{ ...model, cold_costs }] }), status(-1))
})

test('a workload requires its own score and verified bytes', async t => {
  const workload_id = '45d1d352-623c-46ab-a26d-adae50e5701c'
  const approval = { workload_id, quality_by_context: [{ context: 2048, score: 95 }] }
  const model = { id: 'a', path: '/missing', quality: 100 }
  const chat = await conversation(t, {
    workload_id, models: [model, { ...model, id: 'b', workloads: [approval] }]
  })
  const plan = await chat.explain()
  assert.deepEqual(plan.requirements.task, { Workload: workload_id })
  assert.equal(plan.selected, null)
  assert.deepEqual(plan.candidates.map(c => c.reasons), [['MissingEvidence'], ['UnverifiedWorkload']])
  await assert.rejects(open({ workload_id: null, models: [model] }), status(-1))
  await assert.rejects(open({ models: [{ ...model, workloads: [approval, approval] }] }), status(-1))
})

test('context approval requires an exact match even without a quality floor', async t => {
  const model = { id: 'a', path: '/private/a.gguf', quality_by_context: [{ context: 2048, score: 90 }] }
  const chat = await conversation(t, { models: [model] }, { context: 1024 })
  const [candidate] = (await chat.explain()).candidates
  assert.equal(candidate.quality, null)
  assert.ok(candidate.reasons.includes('UnqualifiedContext'))
  await assert.rejects(open({ models: [{ ...model, quality: 90 }] }), status(-1))
})

test('a refused load has a stable plan and a content-free report', async t => {
  const chat = await conversation(t, {
    models: [{ id: 'b', path: '/private/b.gguf', quality: 50 }, { id: 'a', path: '/private/a.gguf' }],
    min_quality: 75, fallback: ['smaller_model', 'cpu']
  })
  assert.equal(await chat.report(), null)
  assert.equal(await chat.explainAnalyze(), null)
  assert.equal(await chat.loadReport(), null)
  const plan = await chat.explain()
  assert.ok(!('completion' in plan))
  assert.equal(plan.selected, null)
  assert.ok(plan.candidates[0].reasons.includes('MissingEvidence'))
  assert.ok(plan.candidates[1].reasons.includes('BelowQualityFloor'))
  await assert.rejects(chat.load(), status(-3))
  const { attempts } = await chat.loadReport()
  assert.deepEqual(attempts.map(a => a.explanation), [plan])
  assert.doesNotMatch(JSON.stringify(attempts), /private|\.gguf/)
  await assert.rejects(collect(chat.stream('unloaded')), status(5))
  await Promise.all([chat.close(), chat.close()])
  await assert.rejects(chat.explain(), status(-2))
})

test('catalog digest verification binds the supplied bytes', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'gen2-node-'))
  t.after(() => rmSync(dir, { recursive: true, force: true }))
  const path = join(dir, 'café.gguf')
  writeFileSync(path, 'bad')
  const entry = { id: 'test', path, sha256: '0'.repeat(64) }
  await assert.rejects(open({ models: [entry] }), status(-3))
  entry.sha256 = createHash('sha256').update('bad').digest('hex')
  const chat = await conversation(t, { models: [entry] })
  assert.equal((await chat.explain()).selected, null)
})

test('two conversations can close independently with outstanding requests', async t => {
  const [a, b] = await Promise.all(['a', 'b'].map(path => conversation(t, path)))
  const pending = Promise.allSettled([a.explain(), a.load(), a.close(), b.explain()])
  const replies = await pending
  assert.equal(replies[2].status, 'fulfilled')
  assert.equal(replies[3].value.selected, null)
  assert.deepEqual(await b.explain(), replies[3].value)
})

test('slow consumption, break, abort, and reuse share one bounded native stream', { skip: !small }, async t => {
  const chat = await conversation(t, small)
  let ticks = 0
  const timer = setInterval(() => ++ticks, 10)
  try {
    await chat.load()
  } finally {
    clearInterval(timer)
  }
  assert.ok(ticks > 1, 'host timers ran while loading')
  t.diagnostic(`10 ms timer callbacks during load: ${ticks}`)
  await assert.rejects(collect(chat.stream('bad\0prompt')))
  for (const tokens of [0, -1, 1.5, 2 ** 32 + 1]) {
    await assert.rejects(collect(chat.stream('bad limit', { tokens })))
  }
  assert.equal(await chat.report(), null)
  const stopped = new AbortController()
  stopped.abort()
  await collect(chat.stream('never run', { signal: stopped.signal })).catch(e => {
    assert.equal(e.name, 'AbortError')
  })
  assert.equal(await chat.report(), null)

  const options = { tokens: 512 }
  const queued = chat.stream('List all the odd numbers below 1000.', options)
  const started = queued.next()
  assert.equal(await chat.cancel(), true)
  if (!(await started).done) await collect(queued)
  assert.equal((await chat.report()).outcome, 'Cancelled')

  const stale = new AbortController()
  const numbers = Array.from({ length: 100 }, (_, i) => i + 1).join(', ')
  const slow = chat.stream(`Copy every number exactly as written, with no extra words: ${numbers}`,
    { ...options, signal: stale.signal })
  for await (const text of slow) {
    assert.ok(text.length)
    await delay(100)
    assert.equal(await chat.report(), null)
    await assert.rejects(collect(chat.stream('overlap')), status(6))
    break
  }
  assert.equal(getEventListeners(stale.signal, 'abort').length, 0)
  const first = await chat.report()
  assert.equal(first.outcome, 'Cancelled')
  const active = new AbortController()
  let deltas = 0
  for await (const text of chat.stream('List the numbers from 1 to 500.', { ...options, signal: active.signal })) {
    assert.ok(text)
    if (++deltas === 1) {
      const flood = Promise.allSettled(Array.from({ length: 512 }, () => chat.report()))
      active.abort()
      const replies = await flood
      assert.equal(replies.filter(r => r.status === 'fulfilled').length, 32)
    }
  }
  assert.ok(deltas > 0)
  const second = await chat.report()
  assert.equal(second.outcome, 'Cancelled')
  assert.notEqual(second.request_id, first.request_id)
  assert.equal(await chat.cancel(), false)

  const prompt = 'Say hello in English.'
  const fresh = chat.stream(prompt, { tokens: 32 })
  const next = fresh.next()
  stale.abort()
  assert.ok((await next).value)
  await collect(fresh)
  const analysis = await chat.explainAnalyze()
  assert.deepEqual(analysis.report, await chat.report())
  assert.ok(['Stop', 'Length'].includes(analysis.report.outcome))
  assert.equal(analysis.load.id, (await chat.loadReport()).id)
  assert.ok(!JSON.stringify(analysis).includes(prompt))

  const iter = chat.stream('List the first 500 numbers.', options)[Symbol.asyncIterator]()
  assert.ok((await iter.next()).value)
  const pending = iter.next()
  const closed = chat.close()
  await assert.rejects(pending, status(-2))
  await closed
})

test('lookup applies to one greedy turn and respects the output cap',
  { skip: !small || process.env.GEN2_TEST_LOOKUP !== '1' }, async t => {
    const chat = await conversation(t, small)
    await chat.load()
    const prompt = 'Copy exactly. The old bridge crosses the river just north of the market.'
    const options = { greedy: true, lookupBlockUs: 16_000 }
    for (const [tokens, decision] of [[32, 'TryLookup'], [2, 'OutputLimit']]) {
      await collect(chat.stream(prompt, { ...options, tokens }))
      const { schedule, report } = await chat.explainAnalyze()
      assert.equal(schedule.prompt_lookup, decision)
      assert.equal(schedule.lookup_block_budget_us, options.lookupBlockUs)
      assert.equal(report.plan.max_tokens, tokens)
      assert.ok(['Stop', 'Length'].includes(report.outcome))
    }
    for (const greedy of [true, false]) {
      await collect(chat.stream(prompt, { greedy, tokens: 8 }))
      const { schedule } = await chat.explainAnalyze()
      assert.equal(schedule.prompt_lookup, undefined)
      assert.equal(schedule.lookup_block_budget_us, undefined)
    }
  })

test('a prepared message only applies to the actual next turn', { skip: !small }, async t => {
  const chat = await conversation(t, small)
  await chat.load()
  assert.equal(await chat.preparation(), null)
  assert.equal(await chat.withdraw(), false)
  for (const bad of ['', 'x\0y', '\ud800', 1]) await assert.rejects(chat.prepareMessage(bad))
  const prompt = 'A private question. Name a blue fruit.'
  async function send(text) {
    assert.ok(await collect(chat.stream(text, { tokens: 8 })))
    assert.equal(await chat.preparation(), null)
    return chat.report()
  }
  async function prepare(opening = false) {
    if (opening) await chat.prepareOpening()
    else await chat.prepareMessage(prompt)
    await assert.rejects(chat.prepareOpening(), status(6))
    await assert.rejects(chat.prepareMessage(prompt), status(6))
    let receipt
    while (!(receipt = await chat.preparation())) await delay(2)
    assert.equal(receipt.status, 'Prepared')
    assert.deepEqual(await chat.preparation(), receipt)
    assert.ok(!JSON.stringify(receipt).includes(prompt))
    return receipt.tokens
  }
  const seed = await send('Name a red fruit.')
  const tokens = await prepare()
  assert.deepEqual(await chat.report(), seed)
  assert.equal(await chat.cancel(), false)
  const submitted = await send(prompt)
  assert.deepEqual(submitted.kv_reuse, { PreparedMessage: tokens })
  assert.deepEqual((await chat.explainAnalyze()).report, submitted)
  const opening = await prepare(true)
  assert.deepEqual(await chat.report(), submitted)
  assert.deepEqual((await send('Name a yellow fruit.')).kv_reuse, { WarmAppend: opening })
  await prepare()
  assert.equal(await chat.withdraw(), true)
  assert.equal(await chat.withdraw(), false)
  assert.ok(!JSON.stringify((await send(prompt)).kv_reuse).includes('PreparedMessage'))
  await chat.prepareMessage(prompt)
  await send('Name a white fruit.')
  await chat.prepareMessage(prompt)
  await chat.close()
})

test('host pressure can deny admission before native loading', { skip: !small }, async t => {
  const chat = await conversation(t, small)
  await chat.signals({ memory: 3 })
  await assert.rejects(chat.load(), status(-3))
  const { attempts } = await chat.loadReport()
  assert.equal(attempts[0].status, 'Denied')
  assert.ok(attempts[0].explanation.candidates[0].reasons.includes('MemoryPressure'))
  assert.equal(await chat.report(), null)
})

test('cold completion estimates rank eligible models and survive execution',
  { skip: !small || !large }, async t => {
    const catalog = {
      models: [
        { id: 'fast', path: small, quality: 85,
          cold_costs: { first_visible_us: 20_000, per_token_us: 5_000, energy_microjoules: 100 } },
        { id: 'quality', path: large, quality: 95,
          cold_costs: { first_visible_us: 10_000, per_token_us: 20_000 } }
      ],
      gpu_layers: 0, completion_target_ms: 100
    }
    const options = { context: 2048, budgetMb: 8192 }
    for (const fields of [{}, { expected_output_tokens: 0 }]) {
      const chat = await conversation(t, { ...catalog, ...fields }, options)
      const plan = await chat.explain()
      assert.deepEqual(plan.completion.estimates, { fast: 'Unknown', quality: 'Unknown' })
      await chat.close()
    }
    for (const fields of [
      { expected_output_tokens: 1 },
      { expected_output_tokens: 10, first_visible_target_ms: 15 },
      { expected_output_tokens: 10, min_quality: 90 }
    ]) {
      const chat = await conversation(t, { ...catalog, ...fields }, options)
      const plan = await chat.explain()
      assert.equal(plan.selected, 'quality')
      if (fields.min_quality) assert.ok(!('fast' in plan.completion.estimates))
      await chat.close()
    }

    const chat = await conversation(t, { ...catalog, expected_output_tokens: 10 }, options)
    const plan = await chat.explain()
    assert.equal(plan.selected, 'fast')
    assert.deepEqual(plan.completion, {
      target: { secs: 0, nanos: 100_000_000 },
      estimates: {
        fast: { Linear: { secs: 0, nanos: 65_000_000 } },
        quality: { Linear: { secs: 0, nanos: 190_000_000 } }
      }
    })
    await chat.load()
    const load = await chat.loadReport()
    assert.equal(load.attempts[0].explanation.selected, 'fast')
    assert.deepEqual(load.commits[0].completion, plan.completion)
    await collect(chat.stream('Count from 1 to 1000 in full.', { tokens: 24 }))
    const analysis = await chat.explainAnalyze()
    assert.equal(analysis.report.plan.max_tokens, 24)
    assert.deepEqual(analysis.load.commits[0].completion, plan.completion)
  })

test('the Rust planner enforces quality, budgets, and authorized context recovery',
  { skip: !small || !large }, async t => {
    const catalog = {
      models: [{ id: 'small', path: small, quality: 80 }, { id: 'large', path: large, quality: 90 }],
      min_quality: 80, gpu_layers: 0
    }
    const wide = await conversation(t, catalog, { budgetMb: 8192 })
    const plan = await wide.explain()
    assert.equal(plan.selected, 'large')
    const budgetMb = plan.candidates.find(c => c.id === 'small').admission.snapshot.memory.total_mb
    await wide.close()
    const limited = await conversation(t, catalog, { budgetMb })
    assert.equal((await limited.explain()).selected, 'small')
    await limited.close()
    const strict = await conversation(t, { ...catalog, min_quality: 85 }, { budgetMb })
    assert.equal((await strict.explain()).selected, null)
    await strict.close()

    const fallback = [{ reduce_context: { prompt_tokens: 1536, output_tokens: 512 } }]
    const chat = await conversation(t, { ...catalog, fallback }, { budgetMb, context: 16384 })
    assert.equal((await chat.explain()).selected, null)
    await chat.load()
    const load = await chat.loadReport()
    assert.equal(load.attempts.length, 2)
    const [first, retry] = load.attempts
    assert.equal(first.status, 'Denied')
    assert.equal(retry.action, 'ReduceContext')
    assert.equal(retry.explanation.selected, 'small')
    assert.equal(retry.explanation.requirements.context, 2048)
    assert.ok(!JSON.stringify(load).includes(small))
    await assert.rejects(collect(chat.stream('over budget', { tokens: 513 })), status(-1))
    const stream = chat.stream('Count from 1 to 1000 in full.', { tokens: 512 })
    let interrupted = false
    for await (const text of stream) {
      assert.ok(text)
      if (!interrupted) interrupted = await chat.cancel()
    }
    assert.ok(interrupted)
    assert.equal((await chat.report()).outcome, 'Cancelled')
    assert.equal((await chat.explainAnalyze()).load.id, load.id)
  })

test('a flood of host requests leaves capacity for cancellation and close', async t => {
  const chat = await conversation(t, 'missing')
  const burst = Array.from({ length: 512 }, () => chat.report())
  const replies = Promise.allSettled(burst)
  assert.equal(await chat.cancel(), false)
  const results = await replies
  assert.ok(results.some(r => r.status === 'fulfilled'))
  const busy = results.filter(r => r.status === 'rejected')
  assert.equal(busy.length, 512 - 32)
  assert.ok(busy.every(r => status(6)(r.reason)))
  assert.equal(await chat.report(), null)

  const outstanding = Promise.allSettled(Array.from({ length: 512 }, () => chat.explain()))
  await chat.close()
  assert.ok((await outstanding).every(r => r.status === 'rejected' && [-2, 6].includes(r.reason.code)))
})

test('versioned failures keep ABI status and omit private paths', async t => {
  const models = [{ id: 'local', path: '/private/model.gguf' }]
  await assert.rejects(open({ models, version: 2 }), {
    code: -1, failureKind: 'invalid_request',
  })
  const chat = await conversation(t, { models, version: 1 })
  await assert.rejects(chat.load(), error => {
    assert.ok(error instanceof Gen2Error)
    assert.equal(error.code, -3)
    assert.equal(error.failureKind, 'load_failed')
    assert.equal(error.failureCode, 'load_failed')
    assert.equal(error.details.version, 1)
    assert.ok(error.details.reasons.includes('MissingArtifact'))
    assert.doesNotMatch(JSON.stringify(error.details), /private|gguf/)
    return true
  })
  assert.equal((await chat.loadReport()).attempts[0].status, 'Denied')
})

test('token cancellation and sibling sessions stay independent', { skip: !small }, async t => {
  const limited = await conversation(t, small, { budgetMb: 1 })
  await assert.rejects(limited.load(), {
    code: -3, failureKind: 'resource_limit', failureCode: 'resource_limit',
  })
  const root = await conversation(t, small)
  assert.equal(await root.invocation(), null)
  await assert.rejects(root.newSession(), status(5))
  await root.load()
  const chat = await root.newSession()
  t.after(() => chat.close())
  assert.deepEqual(await chat.loadReport(), await root.loadReport())
  await root.close()
  const first = chat.stream('Count to one thousand.', { tokens: 512 })
  const started = first.next()
  const token = await chat.invocation()
  assert.equal(typeof token, 'bigint')
  assert.equal(await chat.cancel(token), true)
  if (!(await started).done) await collect(first)
  assert.equal((await chat.report()).outcome, 'Cancelled')
  assert.equal(await chat.cancel(token), false)
  const next = chat.stream('Say hello.', { tokens: 8, greedy: true })
  const answer = collect(next)
  assert.notEqual(await chat.invocation(), token)
  assert.equal(await chat.cancel(token), false)
  assert.ok(await answer)
  assert.ok(['Stop', 'Length'].includes((await chat.report()).outcome))
  const controller = new AbortController()
  const pending = collect(chat.stream('Count to one thousand.', { tokens: 512, signal: controller.signal }))
  controller.abort()
  await pending
  assert.equal((await chat.report()).outcome, 'Cancelled')
})

test('feature bits override exported symbols and malformed terminal events fail', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'gen2-schema-'))
  t.after(() => rmSync(dir, { recursive: true, force: true }))
  const library = join(dir, 'future.so')
  execFileSync(process.env.CC || 'cc', [
    '-x', 'c', '-fPIC', process.platform === 'darwin' ? '-dynamiclib' : '-shared', '-o', library, '-'
  ], { input: String.raw`
    #include <stdint.h>
    #include <string.h>
    typedef struct { int32_t code; uint64_t value; } result;
    unsigned gen2_abi_version(void) { return 1; }
    unsigned gen2_v1_schema_version(void) { return 1; }
    uint64_t gen2_v1_features(void) { return 1ULL << 60; }
    result gen2_v1_open(const char *p, uint64_t b, uint32_t c) { return (result){0, p[0] == 'v' ? 1 : 2}; }
    result gen2_v1_close(uint64_t h) { return (result){0, 0}; }
    result gen2_v1_start(uint64_t h, const char *p, uint32_t n) { return (result){0, 0}; }
    result gen2_v1_start_greedy(uint64_t h, const char *p, uint32_t n, uint32_t us) { return (result){5, 0}; }
    result gen2_v1_load(uint64_t h) { return (result){0, 0}; }
    result write_json(char *p, size_t n, const char *s, int code) {
        size_t size = strlen(s) + 1;
        if (n < size) return (result){4, size};
        memcpy(p, s, size);
        return (result){code, size};
    }
    result gen2_v1_explain(uint64_t h, char *p, size_t n) {
        return write_json(p, n, h == 1 ? "{\"version\":1,\"future\":42}" : "{\"version\":2}", 0);
    }
    result gen2_v1_poll(uint64_t h, char *p, size_t n) {
        return write_json(p, n, "{\"finish\":\"unknown\"}", 3);
    }
    #define STUB(name) void gen2_v1_##name(void) {}
    STUB(open_catalog) STUB(load_report) STUB(signals)
    STUB(report) STUB(explain_analyze) STUB(cancel) STUB(error)
  ` })
  const unsupported = await conversation(t, 'future', { library })
  await assert.rejects(unsupported.load(), /version/)
  const chat = await conversation(t, 'v1', { library })
  assert.equal((await chat.explain()).future, 42)
  await chat.load()
  await assert.rejects(collect(chat.stream('test', { greedy: true })), /lacks greedy/)
  await assert.rejects(collect(chat.stream('test')), /Invalid Gen2 stream event/)
  await assert.rejects(chat.invocation(), /lacks invocation/)
  await assert.rejects(chat.cancel(1n), /lacks invocation/)
})
