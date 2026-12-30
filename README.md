# MVP: transcripción + hablantes + unión

```
data/input/audiencia.mp3
   │ prep   (ffmpeg → WAV 16 kHz mono)
   ├─► asr    Canary-1B-v2, FastConformer-es (NeMo 3.0) o Whisper large-v3 (faster-whisper)
   │                                              → work/<id>/asr_<modelo>.json  palabras con tiempo
   ├─► diar   pyannote Community-1 (4.0.7)        → work/<id>/diar.json          tramos por hablante
   │          (o DiariZen / Nemotron, sección 4)  → work/<id>/diar_<diarizador>.json
   └─► merge  unión por tiempos                   → output/<id>/<modelo>/transcript.{json,txt}
```

Cada paso es un contenedor que arranca, procesa y termina (`docker compose run --rm`), así que
nunca hay dos modelos cargados a la vez. ASR y diarización van en imágenes separadas porque sus
dependencias chocan (NeMo 3.0 fija `lightning<=2.4.0`; pyannote 4 pide `>=2.4`). Whisper usa una
tercera imagen (`whisper/`, faster-whisper): `run.sh` la elige cuando `ASR_MODEL` contiene «whisper».

Funciona **solo con CPU** (modo por defecto) o con **GPU NVIDIA** (sección 8). Los modelos y sus
resultados son los mismos en ambos modos; solo cambia el tiempo de proceso. Por eso la evaluación
de calidad (cpWER, umbral de voces) puede hacerse en CPU antes de comprar la tarjeta.

## 1. Requisitos

- Linux (o Windows con WSL2 + Docker Desktop), Docker Engine + Docker Compose v2.
- 16 GB de RAM. Los contenedores se limitan a 12 GB (`MEM_LIMIT`) para no colgar el equipo.
- ~15 GB libres de disco (imágenes + modelos).

## 2. Acceso a pyannote (una sola vez)

1. Crear cuenta en huggingface.co.
2. Aceptar las condiciones en https://huggingface.co/pyannote/speaker-diarization-community-1
3. Crear un token de **lectura** en https://huggingface.co/settings/tokens

Canary y Parakeet no requieren token.

## 3. Configurar y construir

```bash
cp .env.example .env        # pegar HF_TOKEN; revisar CPU_THREADS (núcleos físicos)
docker compose build        # 10-20 min la primera vez
```

## 4. Procesar una audiencia

```bash
cp /ruta/audiencia_0457.mp3 data/input/
./run.sh audiencia_0457.mp3 --min-speakers 3 --max-speakers 9
```

- Los argumentos después del archivo van a la diarización: `--min-speakers`, `--max-speakers`,
  `--num-speakers`. Preferir min/max: si lo que pyannote detecta no coincide con el número
  pedido, re-agrupa con K-Means forzando ese número; si alguien de la lista no habla, parte la
  voz de otro en dos. Usa como `--min` solo a quienes seguro hablan.
- La primera corrida descarga los modelos a `./models` (varios GB).
- Los pasos ya hechos se saltan. `FORCE=diar ./run.sh ...` rehace solo la diarización;
  `FORCE=all` rehace todo. La unión se rehace siempre.
- Cada paso imprime su tiempo y su RTF (tiempo de proceso / duración del audio). En CPU, el ASR
  transcribe en partes de N min cortadas en silencios (`ASR_SPLIT_MIN`, 3 en `.env.example`) para
  no pasar de la RAM.
- Para reforzar nombres y términos en Canary o Whisper, escribirlos uno por línea en `data/frases.txt` y
  correr `ASR_FRASES=/data/frases.txt ./run.sh ...` (ruta vista desde el contenedor). El worker lo
  hace solo con los nombres de cada audiencia. Es el modo rápido: no cuesta tiempo.

### Comparar modelos sobre la misma audiencia

La diarización no depende del ASR, así que se calcula una vez y se reutiliza:
```bash
./run.sh audiencia_0457.mp3 --max-speakers 9                                          # Canary (por defecto)
ASR_MODEL=nvidia/stt_es_fastconformer_hybrid_large_pc ./run.sh audiencia_0457.mp3     # reutiliza diar.json
# → data/output/audiencia_0457/canary-1b-v2/  y  data/output/audiencia_0457/stt_es_fastconformer_hybrid_large_pc/
```
En el visor se elige la corrida en el selector de arriba.

Medido en CPU (i7-8700, 6 hilos, `ASR_SPLIT_MIN=3`) con una audiencia de 38 min con participantes
por videollamada; «difiere» es la diferencia de palabras respecto de Canary, no un WER contra una
transcripción humana:

| Modelo | RAM pico | Carga | Transcribe | Inglés | Difiere de Canary | Tramos omitidos |
|---|---|---|---|---|---|---|
| `nvidia/canary-1b-v2` | 9,8 GiB (1) | 6 min | 33 min (RTF 0,88) | 0 % | — | 0 |
| `Systran/faster-whisper-large-v3` | 5,7 GiB | 31 s | 15,5 min (RTF 0,41) | 0 % | 10 % | 0 |
| `nvidia/stt_es_fastconformer_hybrid_large_pc` | 2,5 GiB | 25 s | 3,3 min (RTF 0,09) | 0,1 % | 26 % | 0 |
| `nvidia/parakeet-tdt-0.6b-v3` | 5,5 GiB | 2 min | 4,4 min (RTF 0,11) | 14-18 % | 39 % | 9 |

(1) Medido con `bench.sh` en otra audiencia de 20 min. «Tramos omitidos»: silencios de 15 s o más
en el texto donde otro modelo transcribió 20 palabras o más. La diarización tarda aparte unos 40 min
(RTF 1,04) y es común a todos.

Whisper corre con faster-whisper en int8, `beam 1` y en modo por lotes (cada tramo de voz por
separado). En la prueba, `beam 5` se saltó 29 s de habla de videollamada y el modo secuencial se
saltó 4 tramos de 20-36 s; con la configuración por defecto no se saltó ninguno.

Parakeet v3 no tiene selector de idioma: con voz de banda estrecha (teléfono, videollamada) traduce
tramos enteros al inglés. Se probaron partes de 1 y 3 min, atención local y anteponer voz en
español a cada parte; ninguna lo evita. FastConformer-es es de la misma familia que Parakeet pero
entrenado solo en español, así que no puede pasarse a otro idioma: es la opción para un servidor
de 16 GB sin GPU cuando el tiempo importa más que la exactitud; Canary también cabe con
`MEM_LIMIT=12g`, pero tarda unas 10 veces más. Whisper large-v3 queda en medio: la mitad del
tiempo de Canary y el texto más parecido al suyo.

### Medir tiempos (`bench.sh`)

```bash
./bench.sh audiencia_0457.mp3 --min-speakers 3 --max-speakers 9                 # los tres modelos
MODELOS="nvidia/canary-1b-v2" ./bench.sh audiencia_0457.mp3 --max-speakers 9     # solo uno
```
Rehace el ASR de cada modelo y anota carga, transcripción, RTF, RAM pico y palabras; la
diarización se hace una vez (su tiempo sale de `diar.json`). Imprime una tabla y agrega una fila
por modelo a `data/output/tiempos.csv` (Excel, separador `;`). Registros en `data/output/<id>/logs/`.
Para que los tiempos sean comparables, no usar el equipo para otra cosa mientras mide.

Pasos sueltos (útil para depurar):
```bash
docker compose run --rm asr  python asr.py --audio /data/work/X/audio.wav --out /data/work/X/asr_prueba.json
docker compose run --rm diar python diarize.py --audio /data/work/X/audio.wav --out /data/work/X/diar.json --max-speakers 9
docker compose run --rm merge python merge.py --asr /data/work/X/asr_prueba.json --diar /data/work/X/diar.json --out-dir /data/output/X/prueba
```

### Otros diarizadores: DiariZen y Nemotron

Además de pyannote hay dos diarizadores para comparar, elegidos con `DIAR_BACKEND` (en `.env` o
delante del comando). Ambos escriben el mismo formato que pyannote, así que la unión y el visor
no cambian:

| `DIAR_BACKEND` | Modelo | Contenedor | Hablantes | Licencia de los pesos |
|---|---|---|---|---|
| `pyannote` (por defecto) | pyannote Community-1 | `diar` | `--min/--max/--num-speakers` | CC BY 4.0 |
| `diarizen` | DiariZen WavLM-large (BUT) | `diarizen` (propio) | `--min/--max/--num-speakers` | **CC BY-NC 4.0** (no comercial) |
| `nemotron` | NVIDIA Nemotron-3-Diarization | `asr` (Transformers) | hasta 8; ignora los argumentos | OpenMDW (uso comercial permitido) |

```bash
docker compose --profile alternativos build diarizen      # solo la primera vez (Nemotron usa la imagen de asr)
DIAR_BACKEND=diarizen FORCE=diar ./run.sh audiencia_0457.mp3 --min-speakers 3 --max-speakers 9
DIAR_BACKEND=nemotron FORCE=diar ./run.sh audiencia_0457.mp3
# → data/output/audiencia_0457/canary-1b-v2__diarizen/  y  .../canary-1b-v2__nemotron/
```
- Reutilizan el ASR ya hecho; cada diarizador guarda su resultado aparte
  (`work/<id>/diar_diarizen.json`, `diar_nemotron.json`) y su corrida en `<modelo>__<diarizador>/`,
  sin pisar la de pyannote. En el visor aparecen como corridas separadas.
- Solo pyannote reconoce las voces registradas (sección 6): con los otros dos los hablantes salen
  como HABLANTE_N.
- Nemotron no admite más de 8 hablantes: si la audiencia puede tener más, usar pyannote o DiariZen.
- DiariZen agrupa en un solo núcleo, y en audiencias de más de 1 h ese paso puede tardar más que
  todo lo demás (lo imprime como `Clustering.`). `DIARIZEN_STEP=0.2` lo acelera ~4 veces; medir con
  `evaluar.py` si cambia el error.
- En GPU, DiariZen usa torch 2.7.1 con CUDA 12.8 (la 2.1.1 que prueba DiariZen no corre en RTX 50);
  en CPU, 2.1.1.
- Si Hugging Face pide aceptar condiciones para algún modelo, aceptarlas en su página con la cuenta
  del `HF_TOKEN`.

### Medir el error de hablantes (`evaluar.py`)

Para decidir qué diarizador usar hace falta una referencia corregida a mano en al menos una
audiencia (mejor 3 a 5 distintas: con videollamada, con muchas partes, con voces parecidas):

1. Copiar el `transcript.txt` de cualquier corrida a `data/output/<id>/referencia.txt`.
2. Escuchando en el visor, corregir el nombre de cada línea (`[00:01:14] FISCAL: ...`) y partirla
   en dos donde habla otra persona (la hora de la línea nueva puede quedar aproximada o vacía:
   `[] DEFENSA: ...`). Usar siempre el mismo nombre para la misma persona. No hace falta corregir
   el texto.
3. Evaluar todas las corridas de esa audiencia:
```bash
docker compose run --rm merge python evaluar.py --ref /data/output/audiencia_0457/referencia.txt --detalle
```
```
# forma de la salida (cifras de ejemplo, no medidas)
corrida                                      comparadas cobertura hablantes error hablante
canary-1b-v2                                      20006   100,0 %       5/5         4,19 %
canary-1b-v2__diarizen                            20006   100,0 %       5/5         1,65 %
```
El resultado es el **% de palabras con el hablante equivocado** (menor es mejor). Los nombres de la
referencia se emparejan con los SPEAKER_XX de cada corrida de la forma que más palabras acierta; si
la corrida parte a una persona en dos, o junta a dos en una, las palabras sobrantes cuentan como
error. `--detalle` muestra el error por persona y con quién se la confunde. Las palabras se alinean
por texto, así que también sirve para corridas con otro modelo ASR: «cobertura» dice qué parte de la
referencia coincidió. Cada evaluación agrega filas a `data/output/<id>/evaluacion.csv`.

## 5. Salidas

`transcript.txt`
```
[00:00:03] RELATOR: Buenos días, se está grabando la audiencia...
[00:01:14] HABLANTE_02: Señor presidente, en representación de...
```

`transcript.json` (entrada para el paso de roles con LLM):
- `utterances`: `start`, `end`, `speaker_id` (SPEAKER_XX), `speaker` (nombre registrado o HABLANTE_N), `text`.
- `speakers`: tiempo de habla, intervenciones e identificación por voz.
- `words`: cada palabra con su hablante y **cómo** se asignó (`solape`, `cercano`, `vecino`, `suavizado`).
- `qa`: porcentajes por método. Si `por_vecino_pct` > 5 %, hay palabras sin voz detectada cerca:
  revisar alucinaciones del ASR en silencios o voz que la diarización no captó.

### Visor (`visor.html`)

Abrir `visor.html` con doble clic (Chrome, Edge o Firefox) → **Abrir carpeta data** → elegir `data/`.
No necesita servidor ni internet: los archivos se leen en el navegador y no salen del equipo.
- Audio sincronizado: la palabra que suena se resalta y el texto se desplaza solo; clic en una
  palabra, una hora o la línea de tiempo salta a ese punto. Atajos: espacio, ← →, `/` para buscar.
- Línea de tiempo con un carril por hablante y los tramos sin palabras (≥ 10 s) sombreados.
- **Hablantes**: renombrar (juez, fiscal…), «Escuchar» su primera intervención, «Solo» para filtrar.
- **Registro de palabras**: cada palabra con hora, hablante y cómo se asignó; filtros y CSV.
- **Resumen**: QA de la unión, tramos sin palabras y exportar TXT con los nombres puestos.
- Si aún no hay diarización, muestra la transcripción de `work/<id>/asr_<modelo>.json` sin hablantes.

Regla de unión: cada palabra va al hablante con el que más se solapa en la diarización
**exclusiva** (pyannote la entrega sin solapes justamente para esto). Las islas cortas solo se
corrigen si no tienen evidencia de diarización, para no borrar un "Sí." o "Conforme." real.

## 6. Registrar voces (jueces y relator)

La identificación por huella integrada de pyannoteAI es exclusiva de su modelo pago (Precision-2).
Aquí se implementa con los embeddings que Community-1 entrega por hablante.

Opción A, desde una audiencia ya procesada (la más práctica):
```bash
# en transcript.txt ves que HABLANTE_01 era el relator; su SPEAKER_XX está en transcript.json → speakers
docker compose run --rm diar python enroll.py from-diar --name relator --diar /data/work/aud01/diar.npz --speaker SPEAKER_00
```

Opción B, desde muestras limpias (30-90 s de una sola voz, cualquier formato):
```bash
mkdir -p voices/samples && cp relator_1.wav voices/samples/
docker compose run --rm diar python enroll.py audio --name relator --file /voices/samples/relator_1.wav
```

Repetir con 2-3 audiencias o muestras por persona: se promedian y la huella se vuelve más estable.
Las huellas quedan en `voices/voiceprints.json` (dato biométrico: restringir acceso) y
`diarize.py` las usa automáticamente.

Calibración del umbral (`VOICE_THRESHOLD`, por defecto 0.5): en cada `diar.json`, el campo
`similarity` muestra la similitud de cada hablante con cada voz registrada. Con 5-10 audiencias
revisadas, pon el umbral entre el valor más bajo de aciertos y el más alto de no-aciertos.

## 7. Modo sin internet

Después de la primera corrida, en `.env`: `HF_HUB_OFFLINE=1`. Los contenedores usan solo
`./models` y no envían nada fuera del equipo.

## 8. Pasar a GPU (cuando llegue la tarjeta)

Requisitos: GPU NVIDIA Turing o posterior, driver **>= 580**, NVIDIA Container Toolkit
(https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html):
```bash
sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
sudo docker run --rm --runtime=nvidia --gpus all ubuntu nvidia-smi    # la GPU se ve desde Docker
```
En `.env`, descomentar el bloque **Perfil GPU** de `.env.example`:
```
COMPOSE_PATH_SEPARATOR=:
COMPOSE_FILE=docker-compose.yml:docker-compose.gpu.yml
TORCH_INDEX_URL=https://pypi.org/simple
ASR_SPLIT_MIN=5
```
`COMPOSE_PATH_SEPARATOR=:` es obligatorio en Windows (allí el separador por defecto es `;` y sin
esa línea Docker busca un archivo llamado `docker-compose.yml:docker-compose.gpu.yml`).
Luego `docker compose build asr diar whisper`. Nada más cambia: mismos scripts, mismos resultados.
Whisper también pasa a GPU (float16): la imagen incluye cuBLAS 12 y cuDNN 9 solo en este modo.
Cada paso imprime el pico de memoria GPU (`gpu_peak_gb`), útil para confirmar el tamaño de tarjeta.
`ASR_SPLIT_MIN` sigue haciendo falta en GPU: la primera capa del modelo usa memoria proporcional al
largo de cada parte, y con partes de 30 min puede agotar 16 GB. Partes de 5 min casi no cuestan tiempo.
Si aun así una parte agota la GPU, `asr.py` la reintenta partida en dos (hasta partes de 1 min) y lo
avisa con `!! parte N: ... Se reintenta en dos partes`. Al empezar, el ASR imprime una línea
`GPU: <tarjeta>, <memoria>, torch <versión> (CUDA <versión>), asignador <clásico|expandable_segments ACTIVO>`.

En Windows con 32 GB de RAM, dar a WSL2 casi toda la memoria (`%UserProfile%\.wslconfig`:
`[wsl2]` `memory=26GB` `swap=16GB`, luego `wsl --shutdown`) y subir `MEM_LIMIT=20g`.

Si dos personas lanzan `run.sh` a la vez, o el worker (sección 10) está procesando una audiencia, la
segunda espera su turno: nunca hay dos modelos en la GPU al mismo tiempo. En Linux el candado es
`flock` sobre `data/.pipeline.lock`, que el sistema suelta solo si el proceso muere; en Git Bash, que
no trae `flock`, es la carpeta `data/.lock` con el número de proceso. `run.sh` también detiene el LLM
del worker si quedó cargado.

## 9. Problemas comunes

| Síntoma | Causa / solución |
|---|---|
| Contenedor termina con código 137 | Superó `MEM_LIMIT`. Bajar `ASR_SPLIT_MIN` (p. ej. 5) o usar Parakeet |
| Windows/WSL2: código 137 aunque el equipo tiene 16 GB | WSL2 usa por defecto la mitad de la RAM. En `%UserProfile%\.wslconfig`: `[wsl2]` `memory=13GB`, luego `wsl --shutdown` |
| Muy lento en CPU | Confirmar `CPU_THREADS` = núcleos físicos; probar `nvidia/stt_es_fastconformer_hybrid_large_pc`; correr de noche en lote |
| Parakeet: tramos del texto en inglés | Parakeet v3 ignora `ASR_LANG` y traduce la voz de teléfono/videollamada. Usar Canary o FastConformer-es (sección 4) |
| `No se pudo cargar pyannote/...` | Falta `HF_TOKEN` o no se aceptaron las condiciones del modelo |
| GPU: `CUDA driver version is insufficient` | Driver < 580: `TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126` y `docker compose build --no-cache asr diar` |
| GPU: `no kernel image is available` | GPU anterior a Turing (V100, P100): misma solución cu126 |
| GPU en Windows: `CUDA driver error: device not ready` / `Failed to create GPU mapping` | El asignador «expandable segments» de PyTorch falla en WSL2. NeMo lo activa por su cuenta al transcribir (pisa `PYTORCH_CUDA_ALLOC_CONF`); `asr.py` se lo impide desde esta versión. Si la línea `GPU: ...` del registro no aparece, la imagen es vieja: `docker compose build asr`. Si aparece y falla igual: bajar `ASR_SPLIT_MIN` a 3, `wsl --shutdown` y reabrir Docker Desktop |
| GPU en Windows: `compose file "docker-compose.yml:docker-compose.gpu.yml" ... is invalid` | Falta `COMPOSE_PATH_SEPARATOR=:` en `.env` |
| `/bin/sh^M: bad interpreter`, `set: Illegal option -` o `pipefail\r` | Scripts con finales CRLF (copia hecha en Windows). `.gitattributes` los fija en LF; en una copia vieja: `sed -i 's/\r$//' *.sh merge/prep.sh` y reconstruir `merge` |
| DiariZen en GPU: `no kernel image is available` / `sm_120 is not compatible` | Imagen construida con torch 2.1.1. Confirmar que `.env` tiene el perfil GPU (`COMPOSE_FILE` con `docker-compose.gpu.yml`) y `docker compose --profile alternativos build --no-cache diarizen`: el build imprime `torch 2.7.1+cu128` |
| Build de DiariZen: `inconsistent Name: expected 'jinja2'` / `flit_core` | Copia vieja de `diar/Dockerfile.diarizen`: actualizar el repositorio y reconstruir |
| `DIAR_BACKEND desconocido` | Valores válidos: `pyannote`, `diarizen`, `nemotron` |
| `== otra corrida o el worker usa el pipeline; esperando turno...` | Normal: hay otra audiencia procesándose (`journalctl -u transcriptor-worker` muestra si es el worker). En Git Bash el mensaje es `otra corrida está en curso`; si nadie está procesando, borrar `data/.lock` |
| Se cortó la luz a mitad de un paso | Nada que hacer: cada paso escribe en un `.part` y lo renombra al terminar, así la siguiente corrida rehace el paso cortado en vez de aceptar un archivo a medias. Los `.part` que queden se pueden borrar |
| Archivos de `data/` con dueño root | `run.sh` los devuelve al usuario al final; si corres pasos sueltos: `sudo chown -R $USER data` |

## 10. Worker conectado al portal

En producción nadie lanza `run.sh`: el worker (`worker/`) consulta la cola del portal de actas,
descarga cada audio, corre estos mismos pasos y devuelve `transcript.json`. Después de que Relatoría
confirma las voces, también clasifica los actos y redacta los resúmenes con un LLM local (llama.cpp,
servicio `llm` de `docker-compose.yml`). Corre como servicio de systemd y siempre inicia él la
conexión. Instalación y funcionamiento: [worker/README.md](worker/README.md).

## Estructura

```
docker-compose.yml  docker-compose.gpu.yml  run.sh  bench.sh  .env.example  .gitattributes  visor.html
asr/    Dockerfile  asr.py                 (modelos NeMo: Canary, FastConformer, Parakeet)
whisper/ Dockerfile  whisper_asr.py        (Whisper con faster-whisper; misma salida que asr.py)
diar/   Dockerfile  diarize.py  enroll.py  voices.py
        Dockerfile.diarizen  diarize_diarizen.py  diarize_nemotron.py  turns.py  test_turns.py
merge/  Dockerfile  merge.py  prep.sh  evaluar.py  test_merge.py  test_evaluar.py   (los tests corren durante el build)
worker/ worker del portal: cola, pipeline y LLM (python3 -m worker; ver worker/README.md)
data/{input,work,output}   data/worker/<uuid>/ (trabajos del portal)   models/  models/llm/   voices/
```
