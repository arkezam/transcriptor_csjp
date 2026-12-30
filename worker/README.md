# Worker del portal de actas

Programa que corre en el PC con GPU y atiende la cola del portal. El worker siempre inicia la
conexión: por `127.0.0.1` si el portal corre en el mismo PC (el piloto, ver
[DESPLIEGUE_PC_RYZEN.md](../../DESPLIEGUE_PC_RYZEN.md)), o por el túnel WireGuard si está en otro servidor.

```
Servidor (portal)                                   PC con GPU (worker)
                               ◄── POST /reclamar        cada 15 s mientras no hay trabajo
TRANSCRIPCION                  ──►
                               ◄── GET  /audio           verifica SHA-256 → data/worker/<uuid>/
                                   prep → asr → diar → merge   (los mismos contenedores de run.sh)
                               ◄── PUT  /latido          cada 60 s y en cada paso: paso y avance
                               ◄── PUT  /resultados/transcripcion   borra el audio y los intermedios
Relatoría confirma las voces y pide la IA
ANALISIS_IA o REDACCION        ──►
                               ◄── GET  /contexto        intervenciones con el rol, sin nombres
                                   levanta llama.cpp → clasifica → redacta
                               ◄── PUT  /resultados/analisis
```

- **Un trabajo a la vez y un modelo a la vez.** Antes de transcribir se detiene el LLM. El LLM queda
  cargado entre dos análisis y se descarga tras 10 minutos sin uso.
- **Comparte el candado con `run.sh`** (`flock` sobre `data/.pipeline.lock`). Si alguien corre
  `run.sh` a mano, el worker espera a que termine para reclamar.
- **Solo la biblioteca estándar de Python.** Basta el `python3` de Ubuntu: no hay `pip` ni entorno
  virtual que mantener.
- **No registra lo que se dijo en la audiencia.** El registro solo muestra pasos, tiempos y cifras.
- **Refuerzo de nombres.** Con cada transcripción el servidor manda los nombres de la audiencia y los
  términos del glosario. El worker los escribe en `data/worker/<uuid>/frases.txt`, que se borra con la
  carpeta al entregar, y `asr.py` los refuerza en Canary (`ASR_REFUERZO_ALFA`, 1.0; 0 lo apaga). Es el
  modo rápido, con un solo candidato: probado con una audiencia de 20 minutos, corrigió los apellidos
  sin costar tiempo, mientras que la búsqueda en haz tardaba el doble y borraba frases del literal.
  Con Whisper las mismas frases van como pista (`WHISPER_HOTWORDS_TOKENS`, 150; 0 la apaga). La pista
  ocupa parte de los 448 tokens que Whisper tiene por tramo: por eso solo entran nombres completos y
  términos, sin repetir palabras. Probado solo con audio sintético: falta medirlo con una audiencia.

## Qué pasa cuando algo falla

| Situación | Qué hace |
|---|---|
| Corte de luz o reinicio de Windows a mitad de un trabajo | Sin latidos, el servidor devuelve el trabajo a la cola a los 10 min. Al volver, el worker lo retoma sin repetir los pasos terminados: cada paso escribe en un `.part` y lo renombra al final |
| `systemctl stop` o apagado ordenado | Corta el contenedor en curso y avisa al servidor, que devuelve el trabajo a la cola enseguida |
| Se cae el túnel | Espera cada vez más, hasta 5 min entre intentos. Los resultados se reenvían; repetirlos no duplica nada |
| El servidor reasignó el trabajo (409) | Lo abandona sin avisar nada |
| El audio no tiene la huella esperada | Lo descarga de nuevo. Si vuelve a fallar, informa una falla que se reintenta |
| El WAV no dura lo mismo que el audio del portal | El audio está dañado o incompleto: falla sin reintento y la audiencia queda en «Error» |
| Un paso falla o supera su tiempo máximo | Falla que se reintenta (3 intentos en total). Los archivos se guardan 24 h para retomarlo |
| El PC no tiene LLM configurado | Falla sin reintento. El portal conserva la clasificación por reglas |
| El LLM responde algo que no sirve | Reintenta con otra semilla. Si vuelve a fallar, esa intervención queda sin redactar o ese lote con la clasificación por reglas |

## Instalación en el PC (Ubuntu en WSL)

Requisitos previos, de la guía del PC: Ubuntu 24.04 en WSL con systemd (`systemctl is-system-running`
responde), Docker Engine dentro de WSL con NVIDIA Container Toolkit, y WireGuard para Windows
con el túnel activo.

El worker no necesita FFmpeg ni LibreOffice: el pipeline trae FFmpeg en su imagen. Si el backend
también corre en este PC, instálalos con la sección «FFmpeg y LibreOffice» del README del backend.

**1. Pipeline.** Clonar en el disco de Linux, no en `/mnt/c` ni `/mnt/d` (leer archivos de Windows
desde WSL es muy lento). Configurar `.env` con el perfil GPU y construir las imágenes (README del
pipeline, secciones 3 y 8):
```bash
git clone <repositorio> ~/transcriptor_csjp && cd ~/transcriptor_csjp
cp .env.example .env            # perfil GPU, HF_TOKEN
docker compose build asr diar merge
```
Procesar una audiencia de prueba con `./run.sh` descarga los modelos. Después, `HF_HUB_OFFLINE=1`
en `.env`.

**2. LLM.** Descargar el archivo GGUF del modelo elegido en `models/llm/` y poner su nombre en `.env`:
```
LLM_ARCHIVO=qwen3.5-9b-q8_0.gguf
LLM_CONTEXTO=32768
```
Probar que carga en la GPU y detenerlo:
```bash
docker compose --profile llm up -d llm
docker compose --profile llm logs -f llm     # esperar «server is listening»; debe decir que carga todas las capas en la GPU
curl -s 127.0.0.1:8081/health                # {"status":"ok"}
docker compose --profile llm stop llm
```
Si los registros dicen que no encuentra la GPU, la imagen no trae soporte para la tarjeta: probar otra
etiqueta en `LLM_IMAGEN_GPU`. Cuando funcione, fijar esa etiqueta para que una actualización no
cambie los resultados.

**3. Worker.**
```bash
cp worker/worker.env.example worker/worker.env
nano worker/worker.env                        # SERVIDOR_URL y WORKER_ID
python3 -m worker --diagnostico
```
El diagnóstico revisa Python, Docker, la GPU, las imágenes, el LLM, el servidor y los permisos, sin
reclamar trabajos. Cada línea con `FALTA` dice cómo resolverlo.

**4. Prueba con un trabajo.** Subir en el portal un audio de prueba, nunca uno real mientras no esté
la aprobación de seguridad y legal, y procesarlo a la vista:
```bash
python3 -m worker --una-vez --debug
```

**5. Servicio.**
```bash
sudo ./worker/instalar.sh
journalctl -u transcriptor-worker -f
```
El instalador revisa el grupo `docker`, Python y systemd, deja `worker.env` legible solo por el
usuario, corre el diagnóstico e instala `transcriptor-worker.service`.

**6. Que WSL arranque con Windows.** El servicio vive dentro de WSL, que solo se inicia cuando algo
lo llama. En PowerShell como administrador, en Windows (cambia `Ubuntu` por el nombre que muestra
`wsl -l -v` si es otro):
```powershell
$a = New-ScheduledTaskAction -Execute "wsl.exe" -Argument "-d Ubuntu --exec sleep infinity"
$t = New-ScheduledTaskTrigger -AtStartup
Register-ScheduledTask -TaskName "WSL worker" -Action $a -Trigger $t -User "$env:USERNAME" -Password "<tu clave>" -RunLevel Highest
```
Comprobarlo reiniciando Windows sin iniciar sesión: por AnyDesk, `wsl -l -v` debe mostrar Ubuntu en
ejecución y `systemctl status transcriptor-worker` activo.

## Operación

| Para | Comando |
|---|---|
| Ver qué hace | `journalctl -u transcriptor-worker -f` |
| Detener o arrancar | `sudo systemctl stop transcriptor-worker` · `sudo systemctl start transcriptor-worker` |
| Actualizar | `git pull`, reconstruir las imágenes que cambiaron y `sudo systemctl restart transcriptor-worker` |
| Ver la salida completa de los contenedores | Agregar `--debug` al `ExecStart` del servicio, o correr `python3 -m worker --una-vez --debug` con el servicio detenido |
| Cambiar de modelo de LLM | Cambiar `LLM_ARCHIVO` en `.env`. El portal guarda el modelo con cada resultado |

**Huellas de voz.** El worker no identifica voces registradas (`USAR_HUELLAS_VOZ=0`): son datos
biométricos y requieren la aprobación legal. Relatoría confirma las voces en el portal.

**Archivos en el PC.** Al entregar una transcripción se borran el audio y los intermedios. Los de un
trabajo fallido se guardan `RETENER_FALLIDOS_HORAS` (24 h) para retomarlo y luego se borran solos.

## Cómo trabaja el LLM

- **Clasificar** (`ANALISIS_IA`). Lotes de 30 intervenciones (`LLM_LOTE`) con 3 vecinas antes y
  después como contexto (`LLM_VECINOS`). Cada una va con su rol, su tiempo y la sugerencia de las reglas.
  El esquema JSON obliga a elegir un acto de la lista cerrada del portal y a devolver exactamente las
  intervenciones pedidas. Las que Relatoría clasificó a mano van solo como contexto.
- **Redactar.** Una consulta por resumen o informe, según el acto final. Responde la redacción y de
  1 a 4 citas literales; el portal verifica que las citas estén en lo dicho. Nunca redacta fórmulas,
  resoluciones ni lo que escribió Relatoría.
- **Instrucciones** en [prompts/](prompts/). La versión que se guarda con cada resultado
  (`versionPrompt`) sale del contenido de esos archivos: editar un prompt cambia la versión sola.
- Lo dicho en la audiencia va dentro de `<intervencion>`, con `<` y `>` neutralizados, para que no
  pueda pasar por instrucciones.

## Configuración

Los valores y su explicación están en [worker.env.example](worker.env.example). Lo que comparte con
los contenedores va en el `.env` del pipeline: `ASR_MODEL`, `DIAR_BACKEND`, `LLM_ARCHIVO`,
`LLM_CONTEXTO`, `LLM_PUERTO`. Las variables de entorno mandan sobre `worker.env`, y `worker.env`
sobre el `.env` del pipeline, igual que en docker compose.

## Problemas comunes

| Síntoma | Causa y solución |
|---|---|
| `Servidor no disponible (... Connection refused / timed out)` | Túnel WireGuard caído o `SERVIDOR_URL` equivocada. Probar `curl <SERVIDOR_URL>/actuator/health` desde Ubuntu |
| `CERTIFICATE_VERIFY_FAILED` | El servidor usa una CA propia: indicar su certificado en `SERVIDOR_CA` |
| `permission denied ... docker.sock` | El usuario no está en el grupo `docker`: `sudo usermod -aG docker $USER` y volver a entrar |
| `Otra corrida (run.sh) usa el pipeline` | Normal mientras alguien corre `run.sh`. El worker reclama cuando termine |
| `El LLM no terminó de cargar` | `docker compose --profile llm logs llm`. Archivo GGUF incompleto, o contexto demasiado grande para la GPU: bajar `LLM_CONTEXTO` |
| `... no entran en el contexto del LLM` | Intervención muy larga: la redacta Relatoría, o subir `LLM_CONTEXTO` si la GPU lo permite |
| Falla con `exit 137` | Memoria: bajar `ASR_SPLIT_MIN` en `.env` o dar más RAM a WSL en `.wslconfig` |
| `El WAV dura N s y el audio del portal M s` | El audio guardado en el portal está dañado: volver a subir el video |

## Pruebas

Desde la carpeta del pipeline, sin Docker ni GPU:
```bash
python3 -m unittest discover -s worker/tests -t .
```
Incluyen una prueba de punta a punta con un backend falso, un `docker` falso que ejecuta el
`merge.py` real y un llama.cpp falso.
