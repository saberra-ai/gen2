"""Exercise all three SDKs using the same loopback Responses endpoint."""
import asyncio
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Thread

HERE = Path(__file__).resolve().parent
BINDINGS = HERE.parents[1]
sys.path.insert(0, str(BINDINGS / 'gen2-python/src'))
from gen2 import Gen2


class Provider(BaseHTTPRequestHandler):
    def do_POST(self):
        assert self.path == '/v1/responses'
        assert self.headers['Authorization'] == 'Bearer fixture'
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        assert body['model'] == 'test' and body['stream'] and not body['store']
        assert body['input'][0] == {'role': 'user', 'content': 'look up'}
        if body.get('max_output_tokens') == 17:
            assert len(body['input']) == 1
            events = [dict(type='response.output_text.delta', delta='fallback')]
        elif len(body['input']) == 1:
            assert body['tools'][0]['name'] == 'lookup'
            events = [
                dict(type='response.output_item.done', output_index=0,
                     item=dict(type='reasoning', summary=[], encrypted_content='sealed')),
                dict(type='response.output_item.added', output_index=0,
                     item=dict(type='function_call', call_id='a', name='lookup', arguments='')),
                dict(type='response.function_call_arguments.delta', output_index=0, delta='{"key":'),
                dict(type='response.function_call_arguments.delta', output_index=0, delta='3}'),
                dict(type='response.output_item.done', output_index=0,
                     item=dict(type='function_call', call_id='a', name='lookup', arguments='{"key":3}')),
            ]
        else:
            assert body['input'][1]['encrypted_content'] == 'sealed'
            assert body['input'][2]['call_id'] == 'a'
            assert body['input'][3] == dict(type='function_call_output', call_id='a', output='blue')
            events = [dict(type='response.output_text.delta', delta='blue')]
        events.append(dict(type='response.completed', response=dict(usage=dict(input_tokens=8, output_tokens=4))))
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.end_headers()
        for event in events:
            self.wfile.write(f'data: {json.dumps(event)}\n\n'.encode())


async def python_test(root):
    with Gen2().connect(provider='responses', base_url=root, model='test', api_key='fixture') as chat:
        tool = dict(name='lookup', description='Look up', input_schema={'type': 'object'})
        first = [e async for e in chat.cloud_events(dict(prompt='look up', tools=[tool]))]
        assert first[-1]['finish'] == 'tool_call'
        call = next(e['tool_call'] for e in first if 'tool_call' in e)
        assert call['arguments'] == {'key': 3}
        request = dict(results=[dict(id=call['id'], result='blue')], pricing=dict(input=1, output=2))
        reply = [e async for e in chat.cloud_events(request)]
        assert reply[0]['text'] == 'blue'
        assert reply[-1]['estimated_cost_usd'] == 0.000016


    if path := os.environ.get('PIO_TEST_MODEL'):
        endpoint = dict(provider='responses', base_url=root, model='test', api_key='fixture')
        with Gen2().open(path) as chat:
            chat.load()
            private = dict(prompt='private', allow_prompt_on_capacity=endpoint)
            local = [e async for e in chat.cloud_events(private, tokens=8)]
            assert local[-1]['route'] == 'local'
            chat.signals(memory=4)
            allowed = dict(prompt='look up', allow_prompt_on_capacity=endpoint)
            remote = [e async for e in chat.cloud_events(allowed, tokens=17)]
            assert remote[-1]['route'] == 'cloud' and remote[0]['text'] == 'fallback'


if __name__ == '__main__':
    lib = Path(os.environ['GEN2_LIBRARY']).resolve(strict=True).parent
    with ThreadingHTTPServer(('127.0.0.1', 0), Provider) as server, tempfile.TemporaryDirectory() as tmp:
        Thread(target=server.serve_forever, daemon=True).start()
        root = f'http://127.0.0.1:{server.server_port}/v1'
        asyncio.run(python_test(root))
        subprocess.run(['node', BINDINGS / 'gen2-node/build.cjs'], check=True)
        subprocess.run(['node', HERE / 'node.cjs', root], check=True, timeout=30)
        sources = BINDINGS / 'gen2-swift/Sources'
        binary = Path(tmp) / 'cloud'
        subprocess.run(['swiftc', '-I', sources / 'CGen2', '-L', lib, '-Xlinker', '-rpath',
                        '-Xlinker', lib, *sorted((sources / 'Gen2').glob('*.swift')),
                        HERE / 'main.swift', '-o', binary], check=True)
        subprocess.run([binary, root], check=True, timeout=30)
        server.shutdown()
