:loop  
c:\Hackathon\venv\Scripts\python.exe -m uvicorn main:app --env-file .env --host 127.0.0.1 --port 8000  
timeout /t 2  
goto loop  
