# Analisis comparativo de computo paralelo: MLP sobre MNIST

Proyecto Final de Computo Paralelo. Entrena la misma red (784-512-256-10, ReLU,
softmax + entropia cruzada) con tres implementaciones y compara tiempos,
speedup, eficiencia y convergencia:

| Version | Backend | Descripcion |
|---------|---------|-------------|
| V1 | NumPy (1 hilo) | forward y backward escritos a mano en CPU |
| V2 | CuPy | forward, backward y SGD manuales, datos y pesos en VRAM |
| V3 | PyTorch | `torch.nn` en CUDA, SGD sin momentum, float32 sin TF32 |

## Archivos

- `proyecto_mlp_mnist.py`: plantilla con los backends, cronometraje, gradcheck y consistencia.
- `run_experiments.py`: barrido backends x batch, CSV y graficas, referencia SGEMM.
- `requirements.txt`: dependencias (fija versiones antes de entregar).
- `reporte_borrador.md`: borrador del reporte tecnico.
- `results/`: salida de `--mode full` (raw/*.json, logs/, CSV, figuras, env.json).

## Configuracion fija

Semilla 42 (split, pesos He, orden de lotes, NumPy y PyTorch); eta = 0,1 constante;
float32; hilos de CPU = 1 (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`,
`MKL_NUM_THREADS` se fijan antes de importar NumPy); PyTorch sin TF32.

## Reproducir

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
nvidia-smi                      # guarda esta salida para el reporte

# 1. Correctitud
python proyecto_mlp_mnist.py --gradcheck
python proyecto_mlp_mnist.py --consistency

# 2. Prueba de flujo (minutos; agrega --synthetic si no hay internet)
python run_experiments.py --mode quick

# 3. Barrido completo (Protocolos T y C). Usa el pico FP32 de TU GPU (hoja de datos).
python run_experiments.py --mode full --peak-gflops <GFLOPS_FP32>
python run_experiments.py --mode full --resume          # si se interrumpe

# 4. Solo CSV y graficas
python run_experiments.py --analyze-only --peak-gflops <GFLOPS_FP32>
```

Notas:

- Compara solo corridas hechas en la misma sesion y maquina (Colab/Kaggle: toda la tabla en una sesion).
- Si NumPy a batch 32 tarda mas de 10 min por corrida: `--epochs-timing 2` y documentalo.
- Para el alcance completo de NumPy usa `--reps-numpy 2` (o 3 si alcanza el tiempo).
- Convergencia con los 4 batches en GPU: `--conv-batches 32 128 512 2048`.

## Salidas

`timing.csv`, `summary.csv`, `convergence.csv`, `time_to_acc.csv`, `env.json`,
`hardware_peak.json`, `fig_desglose.png`, `fig_speedup.png`, `fig_gflops.png`,
`fig_convergencia.png`, `fig_convergencia_batches.png`.

## Reporte

El reporte esta en `reporte/reporte.html` (fuente) y `reporte/reporte.pdf`. Las figuras se generan
por script a partir de los CSV de `results/`; para reconstruirlo despues de repetir el barrido:

```bash
python reporte/make_report_figures.py --results results --out reporte/figuras
python reporte/build_pdf.py          # requiere: pip install playwright && playwright install chromium
```

## Declaracion de uso de IA

Se uso Claude (Anthropic) como apoyo para redactar el codigo de backward/SGD, el README y
el borrador del reporte. <!-- Edita: describe con precision que genero la herramienta y que
reviso/modifico tu. El enunciado exige declararlo y poder explicar cada linea en la defensa. -->

## Codigo base y referencias

Plantilla proporcionada por el profesor (`proyecto_mlp_mnist.py`, `run_experiments.py`).
Ver referencias en el reporte.
