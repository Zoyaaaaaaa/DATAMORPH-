import requests, json, time

session_id = 'c54681eb-6c9e-4d48-9fe7-bd6f62fde144'

# 1. Upload dataset
with open('C:/Users/Os/Documents/PP/MCP/svd-mcp/hotels.csv', 'rb') as f:
    files = {'file': ('hotels.csv', f, 'text/csv')}
    r = requests.post('http://127.0.0.1:8000/datasets/upload?session_id=' + session_id, files=files)
    print('1. Upload:', r.status_code)
    data = r.json()
    dataset_id = data['dataset_id']
    print('   Dataset ID:', dataset_id)
    print('   Rows:', data['rows'], 'Columns:', data['columns'])

# 2. Start generation
r2 = requests.post('http://127.0.0.1:8000/generation/start', json={
    'session_id': session_id,
    'dataset_id': dataset_id,
    'user_request': 'Generate 100 synthetic guest records similar to the source dataset.',
    'target_rows': 100
})
print('2. Start generation:', r2.status_code)
if r2.status_code == 200:
    job_id = r2.json()['job_id']
    print('   Job ID:', job_id)
    
    # 3. Poll status
    for i in range(20):
        r3 = requests.get('http://127.0.0.1:8000/generation/status/' + job_id)
        status = r3.json()
        st = status['status']
        node = status.get('current_node')
        it = status.get('state', {}).get('iteration', 0)
        print('   Poll %d: status=%s, node=%s, iter=%d' % (i+1, st, node, it))
        if st in ('completed', 'failed'):
            break
        time.sleep(2)
    
    # 4. Show final report
    state = status.get('state', {})
    if state.get('final_report'):
        print('3. Final Report:')
        print(json.dumps(state['final_report'], indent=2, default=str)[:2000])
    elif status.get('error'):
        print('3. Error:', status['error'])
else:
    print(r2.text)
