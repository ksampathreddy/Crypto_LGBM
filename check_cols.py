import requests
import json
import urllib.parse

try:
    query = 'select * from "BTCUSDT_1m" limit 1'
    res = requests.get('http://localhost:9000/exec?query=' + urllib.parse.quote(query))
    print(res.json())
except Exception as e:
    print("Error:", e)
