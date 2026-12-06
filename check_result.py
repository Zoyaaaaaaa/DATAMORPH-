import requests, json, time

session_id = 'c54681eb-6c9e-4d48-9fe7-bd6f62fde144'
with open('C:/Users/Os/Documents/PP/MCP/svd-mcp/hotels.csv', 'rb') as f:
    files = {'file': ('hotels.csv', f, 'text/csv')}
    r = requests.post('http://127.0.0.1:8000/datasets/upload?session_id=' + session_id, files=files)
    dataset_id = r.json()['dataset_id']

r2 = requests.post('http://127.0.0.1:8000/generation/start', json={
    'session_id': session_id,
    'dataset_id': dataset_id,
    'user_request': 'Generate 100 synthetic guest records similar to the source dataset.',
    'target_rows': 100
})
job_id = r2.json()['job_id']

time.sleep(2)
r3 = requests.get('http://127.0.0.1:8000/generation/status/' + job_id)
status = r3.json()
state = status.get('state', {})
if state.get('final_report'):
    rpt = state['final_report']
    print('=== GENERATION ===')
    print('Status:', rpt.get('generation', {}).get('status'))
    print('Tables:', rpt.get('generation', {}).get('tables'))
    print('Row counts:', rpt.get('generation', {}).get('row_counts'))
    print('Output path:', rpt.get('generation', {}).get('output_path'))
    print('Error:', rpt.get('generation', {}).get('error'))
    print('=== EVALUATION ===')
    print('Decision:', rpt.get('evaluation', {}).get('decision'))
    print('Quality score:', rpt.get('evaluation', {}).get('quality_score'))
    print('Schema valid:', rpt.get('evaluation', {}).get('schema_valid'))
    print('Target met:', rpt.get('evaluation', {}).get('target_requirements_met'))
    print('Critical failures:', rpt.get('evaluation', {}).get('critical_failures'))
    print('=== SUMMARY ===')
    print('Iterations:', rpt.get('iterations'))
    print('Tool calls:', rpt.get('tool_call_count'))
    print('Warnings:', rpt.get('warnings'))
    print('Completed:', state.get('completed'))
else:
    print('No final report yet')
    print('Status:', status.get('status'))
    print('Error:', status.get('error'))
