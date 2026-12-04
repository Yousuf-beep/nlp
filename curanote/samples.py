"""De-identified, synthetic clinical notes used for demos and tests (no real patient data)."""

SAMPLES = [
    {"id": "cardiology", "title": "Cardiology admission: chest pain", "text": """Patient: Ravi Kumar   MRN: 00482913   Date: 12/03/2026
Chief Complaint: Chest pain and shortness of breath for 2 days.
HPI: 62 year old male with history of hypertension and type 2 diabetes presents with substernal chest pain radiating to the left arm, associated with SOB and diaphoresis. Denies fever, cough or palpitations. He developed a dry cough after starting lisinopril last month.
PMH: HTN, T2DM, hyperlipidemia. Status post appendectomy.
Medications: metformin 500 mg PO twice daily, lisinopril 10 mg daily, atorvastatin 40 mg at bedtime.
Allergies: Penicillin (hives), sulfa drugs - rash.
Family History: Father had myocardial infarction at 55. Mother with diabetes.
Exam: BP 168/98, SpO2 96% on RA. Mild bilateral pedal edema.
Assessment: Possible NSTEMI. Hypertension uncontrolled. Cough likely secondary to lisinopril.
Plan: Start aspirin 325 mg PO stat and heparin infusion for suspected NSTEMI. Order troponin, ECG and echocardiogram. Discontinue lisinopril and start losartan 50 mg daily for hypertension. Continue metformin for diabetes. Refer to cardiology for cardiac catheterization. Advise low sodium diet and smoking cessation. Follow up in 2 weeks."""},
    {"id": "pulmonology", "title": "ED note: COPD exacerbation", "text": """Chief Complaint: Worsening breathlessness and productive cough for 4 days.
HPI: 70 year old female with COPD and atrial fibrillation presents with wheezing, productive cough and low grade fever. No chest pain. No hemoptysis. Pneumonia is suspected.
Medications: tiotropium inhaled once daily, apixaban 5 mg twice daily, albuterol 2 puffs every 4 hours as needed for wheezing.
Allergies: NKDA.
Labs: CBC shows leukocytosis. Chest x-ray to rule out pneumonia.
Assessment: COPD exacerbation, probable community acquired pneumonia.
Plan: Nebulizer treatments with albuterol and ipratropium. Start prednisone 40 mg PO daily for 5 days. Start azithromycin 500 mg daily x 3 days for pneumonia. Supplemental oxygen to keep SpO2 above 90%. Continue apixaban for atrial fibrillation. Return if fever worsens or breathing gets harder."""},
    {"id": "primary_care", "title": "Primary care follow-up: diabetes", "text": """Reason for visit: Diabetes follow-up.
History: 54 y/o woman with type 2 diabetes, obesity and hypothyroidism. Reports polyuria, increased thirst and fatigue. Complains of diarrhea since starting metformin. Denies blurred vision or numbness. No hypoglycemia.
Current medications: metformin 1000 mg twice daily, levothyroxine 75 mcg every morning, ibuprofen as needed for knee pain.
Allergies: allergic to peanuts (anaphylaxis) and latex.
Family history: brother with heart attack, mother had stroke.
Labs: HbA1c 9.2%, TSH normal.
Assessment: Type 2 diabetes, poorly controlled. Metformin-related diarrhea. Osteoarthritis of the knee.
Plan: Decrease metformin to 500 mg twice daily and start empagliflozin 10 mg daily for diabetes. Continue levothyroxine. Stop ibuprofen; use acetaminophen 650 mg every 6 hours as needed for knee pain. Repeat HbA1c in 3 months. Order lipid panel and serum creatinine. Refer to dietitian; recommend regular exercise and diabetic diet. Physical therapy for osteoarthritis."""},
    {"id": "infectious", "title": "Fever clinic: dengue vs malaria", "text": """CC: High fever with chills and body aches x 3 days.
HPI: 28 year old male with fever, headache, myalgia, nausea and vomiting. Has a rash on the trunk. No bleeding. Denies cough or dysuria. Recent travel. Rule out dengue and malaria.
PMH: No significant history. Allergies: no known drug allergies.
Exam: Febrile 39.4 C, tachycardic, dehydrated.
Investigations: Dengue NS1 and malaria smear sent. CBC to evaluate platelets.
Assessment: Suspected dengue fever. Malaria unlikely. Dehydration.
Plan: IV fluids and oral rehydration. Paracetamol 500 mg every 6 hours as needed for fever. Avoid ibuprofen and aspirin. Repeat CBC tomorrow. Return immediately if abdominal pain, bleeding or persistent vomiting."""},
]
