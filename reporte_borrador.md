# Análisis comparativo de cómputo paralelo en el entrenamiento de un MLP sobre MNIST

**Autor(es):** [COMPLETAR] · **Curso:** Cómputo Paralelo · **Fecha:** [COMPLETAR]

> BORRADOR v2. Ya incluye los resultados del barrido completo (3 repeticiones en las tres
> versiones). Lo que sigue marcado con [COMPLETAR] depende de archivos que no he visto
> (`env.json`, figuras) o de datos tuyos (nombres, fecha, declaración de IA).
> Objetivo final: 6 a 10 páginas, al menos 4 figuras con ejes, unidades y leyenda.

## 1. Introducción

Entrenar una red neuronal es esencialmente una cadena de multiplicaciones de matrices.
Este trabajo mide la misma red, con los mismos datos y los mismos pesos iniciales, en tres
niveles de abstracción: (V1) CPU secuencial con NumPy, con la retropropagación escrita a
mano; (V2) GPU explícita con CuPy, controlando qué vive en VRAM y cuándo se sincroniza;
(V3) PyTorch, que delega en cuBLAS/cuDNN. El objetivo es cuantificar y explicar las
diferencias de rendimiento y convergencia, y separar el costo de transferencia del de cómputo.

## 2. Método

### 2.1 Datos y modelo

- Datos: `mnist_784` (`fetch_openml`), escalados a [0,1], split estratificado 60 000 / 10 000, semilla 42.
- Red: 784 → 512 (ReLU) → 256 (ReLU) → 10 (softmax + entropía cruzada media). Pesos con inicialización He (semilla 42), generados una vez en CPU y copiados a las tres versiones. Sesgos en cero.
- Entrenamiento: SGD manual, η = 0,1 constante, sin momentum, float32, mismo orden de lotes en las tres versiones.
- V1 usa un solo hilo (`OMP_NUM_THREADS = OPENBLAS_NUM_THREADS = MKL_NUM_THREADS = 1` antes de importar NumPy); evidencia en `env.json`. V3 se ejecuta sin TF32.

### 2.2 Derivación del backward

Con lote de tamaño B, Z = A_prev W + b, A = ReLU(Z), P = softmax(Z3):

- L = (1/B) Σᵢ [ log Σⱼ exp(Z3ᵢⱼ) − Z3ᵢ,yᵢ ], de donde ∂L/∂Z3 = (P − onehot(y)) / B.
- dW3 = A2ᵀ dZ3, db3 = Σ filas(dZ3).
- dA2 = dZ3 W3ᵀ, dZ2 = dA2 ⊙ 1[Z2 > 0]; dW2 = A1ᵀ dZ2, db2 = Σ filas(dZ2).
- dA1 = dZ2 W2ᵀ, dZ1 = dA1 ⊙ 1[Z1 > 0]; dW1 = Xᵀ dZ1, db1 = Σ filas(dZ1). No se calcula dX de la primera capa.
- Actualización: W ← W − η dW, b ← b − η db.

[COMPLETAR: pasar a mano la derivación de dZ3 (softmax + entropía cruzada), porque se pregunta en la defensa.]

### 2.3 FLOPs por iteración (convención: solo GEMM, 2 FLOP por multiplicación-acumulación)

Para una muestra, con capas (i → o): 784→512, 512→256, 256→10.

| Capa | 2·i·o (FLOP) |
|------|-------------:|
| 784 → 512 | 802 816 |
| 512 → 256 | 262 144 |
| 256 → 10 | 5 120 |
| **Forward** (suma) | **1 070 080** |

- dW (3 capas): igual que forward = 1 070 080.
- dA (solo capas 2 y 3, la capa 1 no lo necesita): 262 144 + 5 120 = 267 264.
- **Total por muestra: 2 407 424 FLOP.** Por época (60 000 muestras): ≈ 144,4 GFLOP, constante sea cual sea el batch.
- Por iteración: 77,0 M (B = 32), 308,2 M (128), 1 232,6 M (512), 4 930,4 M (2048).
- Iteraciones por época: 1875, 469, 118, 30. Coincide con `flops_per_sample()` de `run_experiments.py` (verificado).

### 2.4 Protocolos

- **Protocolo T (tiempos):** 3 épocas; batch 32, 128, 512, 2048; **3 repeticiones** en NumPy, CuPy y PyTorch. Se reportan H→D, D→H, cómputo puro (con warm-up y sincronización) y total; la evaluación en test se reporta aparte.
- **Protocolo C (convergencia):** 20 épocas, evaluación en test por época fuera del cronómetro, 1 repetición. NumPy solo con batch 128; CuPy y PyTorch con los 4 batches.
- **Definiciones:** `transfer_s` = H→D (datos, pesos, permutaciones) + D→H (pesos finales); `compute_s` = suma del tiempo de entrenamiento por época con sincronización; `total_s` = transfer + compute.
- **Speedup:** S = T_numpy / T_gpu, en cómputo y en total. **Eficiencia:** GFLOP/s alcanzados frente a un SGEMM 4096³ de cuBLAS medido (4471 GFLOP/s en esta corrida) y frente al pico teórico FP32.

### 2.5 Hardware y versiones

- GPU: NVIDIA GeForce RTX 3050 Laptop, 6 GB. Python 3.12, Windows.
- Pico teórico FP32 usado en `--peak-gflops`: 5000 GFLOP/s, **estimado**; [COMPLETAR: reemplazar por el valor de la hoja de datos de tu variante exacta y recalcular `eff_vs_peak_pct`, o quitar esa columna y usar solo la eficiencia frente al SGEMM medido, que es más fiable].
- [COMPLETAR desde `env.json`: CPU y núcleos, versión de CUDA (runtime y driver), NumPy, CuPy, PyTorch, cuDNN.]
- Las corridas se hicieron en una sola sesión, sin otras cargas, [COMPLETAR: laptop conectada a la corriente y en modo de alto rendimiento; OneDrive pausado].

## 3. Verificación de correctitud

- **Gradcheck** (red 20-8-6-4, float64, ε = 1e-5, diferencias centrales): error relativo máximo por parámetro: W1 4,2e-8, b1 7,5e-10, W2 1,3e-8, b2 6,2e-10, W3 1,3e-8, b3 3,5e-10. Aprobado con tolerancia 1e-6.
- **Consistencia entre backends** (`--consistency`, 3 pasos): max|W_numpy − W_cupy| = 1,49e-8 y max|W_numpy − W_torch| = 2,98e-8, ambos muy por debajo de 1e-4.
- **Accuracy final tras 3 épocas** (Tabla 1): las tres versiones coinciden a menos de 0,05 puntos porcentuales en cada batch (p. ej. batch 32: 0,9745 NumPy, 0,9748 CuPy, 0,9739 PyTorch). Por tanto las diferencias de tiempo no se deben a que las versiones calculen cosas distintas.

## 4. Resultados

### Tabla 1: protocolo T (3 épocas, media de 3 repeticiones; tiempos en segundos)

| Backend | Batch | Transfer | Cómputo | Total | Accuracy | GFLOP/s (cómputo) | % del SGEMM |
|---|---:|---:|---:|---:|---:|---:|---:|
| NumPy | 32 | 0 | 13,28 ± 0,26 | 13,28 | 0,974 | 32,6 | 0,7 |
| NumPy | 128 | 0 | 6,43 ± 0,11 | 6,43 | 0,960 | 67,4 | 1,5 |
| NumPy | 512 | 0 | 5,36 ± 0,33 | 5,36 | 0,926 | 81,0 | 1,8 |
| NumPy | 2048 | 0 | 4,96 ± 0,22 | 4,96 | 0,892 | 87,5 | 2,0 |
| CuPy | 32 | 0,076 | 8,70 ± 0,22 | 8,78 | 0,975 | 49,8 | 1,1 |
| CuPy | 128 | 0,084 | 2,25 ± 0,14 | 2,34 | 0,960 | 193,1 | 4,3 |
| CuPy | 512 | 0,092 | 0,562 ± 0,051 | 0,655 | 0,926 | 774,7 | 17,3 |
| CuPy | 2048 | 0,081 | 0,209 ± 0,002 | 0,290 | 0,892 | 2070 | 46,3 |
| PyTorch | 32 | 0,045 | 7,14 ± 0,22 | 7,18 | 0,974 | 60,8 | 1,4 |
| PyTorch | 128 | 0,051 | 1,92 ± 0,10 | 1,97 | 0,960 | 226,0 | 5,1 |
| PyTorch | 512 | 0,050 | 0,476 ± 0,049 | 0,526 | 0,926 | 917,2 | 20,5 |
| PyTorch | 2048 | 0,042 | 0,176 ± 0,003 | 0,218 | 0,892 | 2463 | 55,1 |

Referencia: SGEMM 4096³ con cuBLAS (CuPy) = 4471 GFLOP/s. [COMPLETAR: pegar la columna de pico teórico si se usa.]

### Tabla 2: speedup frente a NumPy de 1 hilo (T_numpy / T_gpu)

| Batch | CuPy cómputo | CuPy total | PyTorch cómputo | PyTorch total |
|---:|---:|---:|---:|---:|
| 32 | 1,53 | 1,51 | 1,86 | 1,85 |
| 128 | 2,86 | 2,76 | 3,35 | 3,26 |
| 512 | 9,54 | 8,19 | 11,27 | 10,20 |
| 2048 | 23,69 | 17,08 | 28,17 | 22,74 |

### Tabla 3: protocolo C (20 épocas, 1 repetición; tiempo de cómputo acumulado)

| Backend | Batch | Cómputo (s) | Accuracy final | Tiempo hasta 95 % (s) | Época al 95 % |
|---|---:|---:|---:|---:|---:|
| NumPy | 128 | 41,37 | 0,9809 | 4,02 | 2 |
| CuPy | 32 | 58,05 | 0,9839 | 2,91 | 1 |
| CuPy | 128 | 14,68 | 0,9811 | 1,37 | 2 |
| CuPy | 512 | 3,61 | 0,9689 | 1,68 | 9 |
| CuPy | 2048 | 1,34 | 0,9447 | no alcanza | – |
| PyTorch | 32 | 41,98 | 0,9840 | 2,22 | 1 |
| PyTorch | 128 | 10,52 | 0,9808 | 1,28 | 2 |
| PyTorch | 512 | 2,93 | 0,9690 | 1,33 | 9 |
| PyTorch | 2048 | 1,10 | 0,9448 | no alcanza | – |

### Figuras

[COMPLETAR: insertar las figuras generadas por script en `results/`, sin editarlas a mano.]
- Figura 1 (`fig_desglose.png`): cómputo vs transferencia y tiempo total.
- Figura 2 (`fig_speedup.png`): speedup en cómputo y en total vs batch.
- Figura 3 (`fig_gflops.png`): GFLOP/s frente a SGEMM y pico.
- Figura 4 (`fig_convergencia.png`): pérdida y accuracy por época y vs tiempo.
- Opcional: `fig_convergencia_batches.png`.

## 5. Análisis crítico

**1. Con batch pequeño la GPU está limitada por latencia, no por aritmética.** El tiempo por iteración de CuPy es casi constante entre batch 32 y 512 (1,55; 1,60 y 1,59 ms), aunque el trabajo por iteración crece 16 veces (de 77 a 1 233 MFLOP). Con batch 32, el GEMM ideal a 4471 GFLOP/s tomaría ≈ 0,017 ms, así que la iteración real es unas 90 veces más lenta que el límite aritmético. El tiempo se va en lanzar kernels, sincronizar y mover datos pequeños. Lo mismo ocurre en PyTorch (1,27; 1,37 y 1,35 ms). La eficiencia frente al SGEMM es de solo 1 a 1,4 % con batch 32 y sube a 46 y 55 % con batch 2048, donde el trabajo por iteración (4,9 GFLOP) amortiza esa latencia. Hasta aquí es lo que muestran los datos; atribuirlo a lanzamiento de kernels, y no a otra causa, es una interpretación que se podría confirmar con un perfilador (p. ej. Nsight Systems), que no se usó. [COMPLETAR si se perfila.]

**2. Por qué NumPy también mejora con batch grande.** Los FLOPs por época son los mismos, pero NumPy pasa de 13,3 s (batch 32) a 5,0 s (batch 2048), un factor 2,7. Con matrices más grandes el BLAS de un hilo aprovecha mejor el caché y los registros, y hay menos sobrecarga de Python por iteración (de 1875 a 30 iteraciones por época). Su rendimiento sube de 33 a 88 GFLOP/s. Esto significa que el speedup depende de contra qué batch se compare, y el máximo (23,7× en cómputo con CuPy, 28,2× con PyTorch) corresponde a batch 2048, mientras que con batch 32 es de solo 1,5× y 1,9×.

**3. Overhead de transferencia.** Se transfieren ≈ 222 MB una sola vez (X_train 188,2 MB, X_test 31,4 MB, etiquetas y pesos ≈ 2,7 MB) más la permutación de cada época. La transferencia tarda 0,04 a 0,09 s según el backend. Eso da un ancho de banda efectivo aproximado de 2,7 GB/s en CuPy y 4,7 GB/s en PyTorch; es una estimación gruesa, porque el tiempo incluye reservas de memoria y memoria pageable, y está por debajo de lo que permite el enlace PCIe. Es un costo fijo, así que su peso relativo crece cuando el cómputo se acorta: representa el 0,9 % del tiempo total en CuPy con batch 32 y el 27,9 % con batch 2048 (en PyTorch, 0,6 % y 19,3 %). Con batch 2048 ya limita el speedup total (17,1× frente a 23,7× en cómputo con CuPy, 22,7× frente a 28,2× con PyTorch). [COMPLETAR: comparar con el ancho de banda teórico de tu enlace PCIe.]

**4. CuPy frente a PyTorch.** PyTorch es entre 1,17 y 1,22 veces más rápido en cómputo en todos los batches, una diferencia pequeña y estable (1,22; 1,17; 1,18; 1,19). Como ambos usan cuBLAS para los GEMM, la diferencia no viene de la multiplicación de matrices sino del resto: en CuPy cada operación elemental (sumas de sesgo, ReLU, máscaras, softmax, actualización) es un kernel aparte con intermedios en VRAM, mientras que PyTorch tiene operadores fusionados y menor sobrecarga por llamada. Es una hipótesis coherente con que la brecha sea una fracción casi constante; no se midió kernel por kernel. La transferencia también favorece a PyTorch (≈ 0,04 a 0,05 s frente a 0,08 a 0,09 s).

**5. Convergencia y esquema de épocas.** Con épocas fijas, el batch grande hace menos actualizaciones (1875, 469, 118 y 30 por época), por lo que aprende menos: tras 3 épocas la accuracy cae de 0,974 (batch 32) a 0,892 (batch 2048), y tras 20 épocas de 0,984 a 0,945. Es una consecuencia de η constante y número fijo de épocas, no un error de implementación: las tres versiones dan lo mismo en cada batch. El batch 2048, el más rápido por época, no llega al 95 % en 20 épocas. El mejor compromiso para llegar a 95 % es batch 128 a 512: 1,28 s (PyTorch) y 1,37 s (CuPy) con batch 128, frente a 2,2 s y 2,9 s con batch 32. Con batch 128 la GPU alcanza ese umbral unas 3 veces más rápido que NumPy (4,02 s frente a 1,37 s y 1,28 s; 2,9× y 3,1×).

**6. Limitaciones.**
- Una sola GPU de laptop y una sola CPU, en una única sesión; los resultados no se extrapolan a otras máquinas.
- Tres repeticiones por celda: las desviaciones son pequeñas (≈ 1 a 10 % del tiempo), pero con n = 3 son estimaciones groseras. Protocolo C con una sola repetición.
- El speedup es contra NumPy de un solo hilo, no contra una CPU multihilo; frente a un baseline multihilo sería menor.
- Una GPU de laptop puede reducir su reloj por temperatura o ahorro de energía. [COMPLETAR: confirmar que estuvo conectada y en alto rendimiento.] La referencia SGEMM varió entre corridas (4006 GFLOP/s en la prueba rápida y 4471 en el barrido), lo que da una idea de la variabilidad del equipo.
- El pico teórico usado es una estimación; la eficiencia frente al SGEMM medido es la más fiable.

## 6. Conclusiones

1. Las tres implementaciones son equivalentes numéricamente (diferencias de pesos < 3e-8 tras 3 pasos; accuracy coincidente a < 0,05 pp), así que la comparación de tiempos es válida.
2. La GPU gana, pero cuánto depende del batch: el speedup en cómputo va de 1,5× (CuPy) y 1,9× (PyTorch) con batch 32 a 23,7× y 28,2× con batch 2048. Con batch pequeño domina la latencia por iteración (≈ 1,3 a 1,6 ms casi constantes), no el cálculo.
3. La transferencia H↔D es un costo fijo de ≈ 0,04 a 0,09 s que pasa de despreciable (≈ 1 %) a significativo (hasta 28 % del total) cuando el cómputo se acorta con batch grande.
4. El mayor rendimiento alcanzado es el 55 % del SGEMM medido (PyTorch, batch 2048): incluso en el mejor caso, las operaciones elementales y las capas pequeñas impiden acercarse al GEMM puro.
5. Rendimiento y convergencia compiten: el batch más rápido por época (2048) no alcanza 95 % en 20 épocas, y el mejor tiempo hasta 95 % se obtiene con batch 128 a 512.

## 7. Declaración de uso de IA

Se usó Claude (Anthropic) para redactar el código de backward/SGD en NumPy, CuPy y PyTorch, el README y este borrador, y para interpretar los resultados. [COMPLETAR: qué revisaste, modificaste y comprobaste tú personalmente; el enunciado exige poder explicar en la defensa cualquier línea de backward y de sincronización. Anota también que la plantilla del profesor no se modificó, salvo [COMPLETAR: cualquier cambio que hayas hecho, p. ej. el parser de `fetch_openml`].]

## Referencias

1. Kirk, D. B. y Hwu, W.-m. W. *Programming Massively Parallel Processors: A Hands-on Approach*. Morgan Kaufmann.
2. LeCun, Y., Bottou, L., Bengio, Y. y Haffner, P. (1998). Gradient-based learning applied to document recognition. *Proceedings of the IEEE*, 86(11), 2278–2324.
3. He, K., Zhang, X., Ren, S. y Sun, J. (2015). Delving deep into rectifiers. *ICCV*.
4. Rumelhart, D., Hinton, G. y Williams, R. (1986). Learning representations by back-propagating errors. *Nature*, 323, 533–536.
5. Documentación de CuPy, PyTorch (CUDA semantics), NVIDIA cuBLAS y cuDNN.
6. Plantilla de código proporcionada por el profesor (`proyecto_mlp_mnist.py`, `run_experiments.py`).
