import unittest
from fastapi.testclient import TestClient
from app.main import app
from app import ml

SAMPLE={"machine_type":"M","air_temperature":300,"process_temperature":310,
        "rotational_speed":1500,"torque":40,"tool_wear":80}

class SmokeTests(unittest.TestCase):
    def test_api(self):
        with TestClient(app) as client:
            self.assertEqual(client.get('/').status_code,200)
            self.assertEqual(client.get('/static/app.js').status_code,200)
            self.assertEqual(client.get('/api/health').json()['status'],'ok')
            m=client.get('/api/metrics').json()
            self.assertEqual(m['dataset_records'],10000)
            self.assertGreaterEqual(len(m['validation']),3)
            r=client.post('/api/predict',json=SAMPLE)
            self.assertEqual(r.status_code,200,r.text)
            result=r.json()
            self.assertTrue(0<=result['score']<=1)
            self.assertEqual(len(result['explanation']),6)
            self.assertAlmostEqual(sum(e['contribution'] for e in result['explanation'])+result['baseline_score'],result['score'],places=4)
            self.assertEqual(client.post('/api/predict',json={**SAMPLE,'torque':-1}).status_code,422)
            pdf=client.get(f"/api/report/{result['id']}.pdf")
            self.assertTrue(pdf.content.startswith(b'%PDF'))
            batch=client.post('/api/batch',files={'file':('sample.csv',(ml.ROOT/'data'/'sample_input.csv').read_bytes(),'text/csv')})
            self.assertEqual(batch.status_code,200,batch.text)
            self.assertEqual(batch.json()['count'],3)
            invalid=client.post('/api/batch',files={'file':('bad.csv',b'machine_type,torque\nM,40\n','text/csv')})
            self.assertEqual(invalid.status_code,422)
            history=client.get('/api/history').json()
            self.assertTrue(any(x['id']==result['id'] for x in history))

if __name__=='__main__': unittest.main()
