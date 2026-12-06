# Streamlit Appointment Attendance App

## تشغيل محلي

من مجلد التطبيق:

```bash
pip install -r requirements_streamlit.txt
streamlit run streamlit_app.py
```

ثم افتح الرابط الذي يظهر في الطرفية، غالبًا `http://localhost:8501`.

## الملفات المطلوبة للنشر

ضع هذه الملفات في نفس مستودع GitHub أو نفس مجلد النشر:

- `streamlit_app.py`
- `model_utils.py`
- `requirements_streamlit.txt`
- مجلد `streamlit_app_artifacts/` وبداخله:
  - `appointment_rf_streamlit.joblib`
  - `metrics.json`

## خصائص التطبيق

- Prediction لموعد واحد.
- رفع CSV والتنبؤ لعدة مواعيد.
- تغيير threshold من الواجهة؛ القيمة الافتراضية `0.55`.
- تنزيل ملف النتائج.
- عرض Accuracy وPrecision وRecall وF1 وROC-AUC.

## نشره على Streamlit Community Cloud

1. ارفع الملفات إلى GitHub repository.
2. افتح Streamlit Community Cloud.
3. اختر repository والفرع.
4. اجعل Main file هو `streamlit_app.py`.
5. اضغط Deploy.

المودل لا يحتاج إلى API key أو قاعدة بيانات.
