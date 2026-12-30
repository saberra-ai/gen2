const assert = require('node:assert/strict')
const {connect} = require('../../gen2-node/index.cjs')

async function test() {
  const chat = await connect({provider:'responses', base_url:process.argv[2], model:'test', api_key:'fixture'})
  try {
    const events = await Array.fromAsync(chat.cloudEvents({
      prompt:'look up', tools:[{name:'lookup',description:'Look up',input_schema:{type:'object'}}],
    }))
    assert.equal(events.at(-1).finish, 'tool_call')
    const call = events.find(e => e.tool_call).tool_call
    assert.deepEqual(call.arguments, {key:3})
    const reply = await Array.fromAsync(chat.cloudEvents({
      results:[{id:call.id, result:'blue'}], pricing:{input:1,output:2},
    }))
    assert.equal(reply[0].text, 'blue')
    assert.equal(reply.at(-1).estimated_cost_usd, 0.000016)
  } finally {
    await chat.close()
  }
}
test().catch(error => { console.error(error); process.exitCode = 1 })
