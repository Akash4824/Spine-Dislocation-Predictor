@echo off
echo Starting Spine Abnormality Classifier...
echo Note: The first launch may take 10-15 seconds to load models.
echo Please wait for the browser to display the content.
python -m streamlit run spine_app.py --server.headless false
pause
