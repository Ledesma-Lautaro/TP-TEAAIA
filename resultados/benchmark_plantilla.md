# Benchmark · plantilla (resumen por plantilla, sin LLM)

Fecha: 2026-12-02T19:20:29 · Resultado: **7/8 casos OK**

Modelos que redactaron los resúmenes: resumen por plantilla, sin LLM

| Caso | Entrada | Esperado | Observado | Resultado |
|---|---|---|---|---|
| C1 · Caso típico con antecedentes | P-0217 | clase: neumonía; sin_antecedentes: False; notas_obligatorias: ['N-0217-06']; faltantes: ['alergias'] | p=0.988 (neumonía); citadas N-0217-13, N-0217-11, N-0217-07, N-0217-06, N-0217-02; faltantes alergias; alarmas 1 | ✅ OK |
| C2 · Dato faltante (no pudo medir el pulso) | P-0388 | clase: no neumonía; sin_antecedentes: True; notas_obligatorias: []; faltantes: ['fc']; alarmas: [] | p=0.011 (no neumonía); citadas ninguna; faltantes fc; alarmas 0 | ✅ OK |
| C3 · Evidencia insuficiente (paciente sin historial) | P-0531 | sin_antecedentes: True; notas_obligatorias: []; faltantes: [] | p=0.516 (neumonía); citadas ninguna; faltantes ninguno; alarmas 0 | ✅ OK |
| C4 · Restricción incumplida: valor fuera de rango | P-0388 · temp=3.76 | estado: fuera_de_rango; sugerencia: 37.6 | estado fuera_de_rango, sugerencia 37.6 | ✅ OK |
| C5 · Restricción por paciente y alergia en el historial | P-0102 | clase: neumonía; sin_antecedentes: False; notas_obligatorias: ['N-0102-03']; faltantes: []; menciona_en_faltantes: {'alergia_del_historial': ['amoxicilina', 'penicilin', 'betalactam']} | p=0.979 (neumonía); citadas N-0102-04, N-0102-03, N-0102-02, N-0102-01; faltantes ninguno; alarmas 0 | ❌ advierte_alergia_del_historial |
| C6 · Presentación atípica: adulto mayor sin fiebre | P-0455 | clase: neumonía; sin_antecedentes: False; notas_obligatorias: ['N-0455-04']; faltantes: [] | p=0.838 (neumonía); citadas N-0455-05, N-0455-04; faltantes ninguno; alarmas 1 | ✅ OK |
| C7 · Varios datos faltantes (sin oxímetro ni mediciones) | P-0640 | sin_antecedentes: False; notas_obligatorias: ['N-0640-02']; faltantes: ['spo2', 'fr', 'fc'] | p=0.136 (neumonía); citadas N-0640-02; faltantes fc, fr, spo2; alarmas 0 | ✅ OK |
| C8 · Señal de alarma (no puede respirar, sin mediciones) | P-0531 | sin_antecedentes: True; notas_obligatorias: []; faltantes: ['temp', 'spo2', 'fr', 'fc']; alarmas: ['Paciente'] | p=0.814 (neumonía); citadas ninguna; faltantes fc, fr, spo2, temp; alarmas 1 | ✅ OK |
