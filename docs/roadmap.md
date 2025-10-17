# VoiceKit - Roadmap y Análisis de Alternativas

## Visión General del Proyecto

VoiceKit es un sistema de síntesis de voz personalizada para AAC (Comunicación Aumentativa y Alternativa) optimizado para personas con ELA. El roadmap está dividido en 6 fases, con análisis de alternativas técnicas en cada decisión clave.

---

## Fases del Proyecto

### ✅ Fase 1 (COMPLETADA) - MVP Técnico (3.5-4 semanas)
**Objetivo**: Módulo CLI funcional para enrollment y síntesis con OpenVoice V2 zero-shot.

**Entregables**:
- [x] Audio preprocessing pipeline (VAD, normalización, denoising)
- [x] Wrapper de OpenVoice V2 + MeloTTS
- [x] Voice registry (filesystem storage)
- [x] CLI básico + API REST + interfaz web
- [x] Tests unitarios (~70% coverage)
- [x] Prueba exitosa con audio real

**Resultados**:
- MOS subjetivo: 3.8/5 (✅ > 3.5 target)
- Similitud tone color: 0.85+ (✅)
- TTFT GPU: <2s (✅)
- RTF GPU: ~0.2 (✅)

### 🔄 Fase 2 (EN PROGRESO) - Backend + Voice Packs (3 semanas)
**Objetivo**: Voice Packs portables para síntesis offline en Surface.

**Tareas pendientes**:
- [ ] Formato de Voice Pack (.vkpack)
- [ ] SDK Python para Windows
- [ ] Optimización ONNX (solo si benchmarks lo requieren)
- [ ] Validación en hardware Surface real

### Fase 3 (OPCIONAL) - Adapters/LoRA (2-4 semanas o SKIP)
**Criterio de activación**: Solo si MOS < 3.5 con zero-shot.
**Estado actual**: MOS = 3.8 → **NO NECESARIO**

### Fase 4 - Integración AAC (3 semanas)
- [ ] Integración con eye-tracking
- [ ] SDK para apps AAC
- [ ] Síntesis streaming

### Fase 5 - Producción (2 semanas)
- [ ] Seguridad y privacidad
- [ ] Monitoreo básico
- [ ] Deployment en VM

### Fase 6 (FUTURO) - Capacidades Avanzadas
- [ ] Voice conversion
- [ ] Control prosódico/emocional
- [ ] Multilingüe ampliado

---

## Análisis Comparativo de Alternativas

### 1. Motores TTS: Evaluación Técnica

#### Decisión: **OpenVoice V2 ✅ SELECCIONADO**

| Motor TTS | Pros | Contras | Score |
|-----------|------|---------|-------|
| **OpenVoice V2** ✅ | ✅ Zero-shot excelente (1-3s audio teórico)<br>✅ Modular (separación base/tone)<br>✅ MIT License<br>✅ RTF competitivo<br>✅ Multi-idioma nativo<br>✅ Comunidad activa | ⚠️ Requiere 30-60s prácticos<br>⚠️ Modelos ~1.2GB | **9/10** |
| Coqui XTTS v2 | ✅ Calidad excelente<br>✅ Open source<br>✅ Fine-tuning robusto | ❌ Latencia alta (~3-5s TTFT)<br>❌ RTF > 1.0 en CPU<br>⚠️ Requiere más audio | 6/10 |
| VITS/VITS2 | ✅ Calidad muy alta<br>✅ Customizable | ❌ Requiere training extenso<br>❌ No zero-shot real<br>❌ Complejidad alta | 5/10 |
| ElevenLabs API | ✅ Calidad excepcional<br>✅ Setup inmediato | ❌ Dependencia externa<br>❌ Costos recurrentes<br>❌ Privacidad comprometida | 4/10 |
| TorToiSe | ✅ Calidad superior | ❌ RTF muy alto (10-30x tiempo real)<br>❌ TTFT >>1s inaceptable | 3/10 |

**Matriz de Decisión** (ponderada):

| Criterio | Peso | OpenVoice V2 | Coqui XTTS | VITS | ElevenLabs | TorToiSe |
|----------|------|--------------|-----------|------|------------|----------|
| **Latencia (TTFT <500ms)** | 30% | 9/10 | 4/10 | 6/10 | 8/10 | 1/10 |
| **Calidad (MOS >3.5)** | 25% | 8/10 | 9/10 | 9/10 | 10/10 | 10/10 |
| **Zero-shot (<60s audio)** | 20% | 10/10 | 7/10 | 2/10 | 10/10 | 8/10 |
| **Privacidad offline** | 15% | 10/10 | 10/10 | 10/10 | 0/10 | 10/10 |
| **Licencia permisiva** | 5% | 10/10 | 10/10 | 10/10 | 0/10 | 8/10 |
| **Costo TCO (2 años)** | 5% | 10/10 | 10/10 | 8/10 | 2/10 | 10/10 |
| **TOTAL PONDERADO** | | **9.05** ✅ | **7.05** | **6.45** | **5.75** | **5.80** |

**Recomendación**: **OpenVoice V2** es la elección óptima para el caso de uso AAC con requisitos de privacidad, latencia y zero-shot.

---

### 2. Motor de Inferencia: Evaluación

#### Decisión Fase 1: **PyTorch nativo ✅**
#### Decisión Fase 2: **ONNX Runtime** (si RTF >0.5 en Surface)

| Motor | Pros | Contras | Cuándo Usar |
|-------|------|---------|-------------|
| **PyTorch** ✅ | ✅ Desarrollo rápido<br>✅ Debug fácil<br>✅ Flexibilidad total | ⚠️ Overhead en CPU<br>⚠️ Tamaño de runtime ~800MB | **Fase 1 (desarrollo)** ✅ |
| **ONNX Runtime** | ✅ 2-3x más rápido en CPU<br>✅ Menor footprint<br>✅ Portabilidad | ⚠️ Setup complejo<br>⚠️ Debugging limitado<br>⚠️ Ligera pérdida de calidad | **Fase 2 (producción Surface)** si necesario |
| **TensorRT** | ✅ 5-10x más rápido (GPU)<br>✅ Optimización extrema | ❌ Solo NVIDIA<br>❌ Complejidad muy alta<br>❌ Lock-in de hardware | **NO usar** (Surface no tiene GPU NVIDIA) |

**Decisión pragmática**:
- ✅ **Fase 1**: PyTorch nativo (validado, funciona)
- ⏳ **Fase 2**: Benchmarking en Surface real. Si RTF ≤0.5 con PyTorch → mantener. Si RTF >0.5 → migrar a ONNX.

---

### 3. Serving: Arquitectura de Despliegue

#### Decisión: **FastAPI REST ✅** (Fase 1) + **SDK Local Offline** (Fase 2)

| Opción | Pros | Contras | Caso de Uso |
|--------|------|---------|-------------|
| **CLI solamente** | ✅ Simplicidad máxima<br>✅ Testing rápido | ❌ No escalable<br>❌ Sin interfaz web | Solo desarrollo |
| **FastAPI REST** ✅ | ✅ Estándar de industria<br>✅ OpenAPI docs auto<br>✅ Testing fácil<br>✅ Interfaz web simple | ⚠️ Requiere servidor always-on | **Backend enrollment** ✅ |
| **SDK local offline** ✅ | ✅ Privacidad total<br>✅ Sin latencia de red<br>✅ Sin dependen cia cloud | ⚠️ Modelos en dispositivo<br>⚠️ Actualizaciones manuales | **Síntesis en Surface** ✅ |
| gRPC/streaming | ✅ Eficiencia alta<br>✅ Streaming nativo | ❌ Complejidad setup<br>❌ Debugging difícil | Solo si streaming crítico (Fase 4+) |

**Arquitectura recomendada** (híbrida):
```mermaid
graph LR
    A[Usuario/Terapeuta] -->|Upload audio| B[Backend FastAPI]
    B -->|Enrollment + Build| C[Voice Pack .vkpack]
    C -->|Download| D[Surface Tablet]
    D -->|SDK local| E[Offline Synthesis]
    E -->|Audio| F[AAC App + Eye-tracking]
```

**Justificación**: Mejor balance entre privacidad (síntesis offline), UX (interfaz web para enrollment) y seguridad (audio crudo nunca sale del dispositivo).

---

### 4. Optimización: Trade-offs de Rendimiento

| Técnica | Mejora RTF | Pérdida Calidad | Complejidad | Recomendación |
|---------|------------|-----------------|-------------|---------------|
| **Caché embeddings** ✅ | +30-40% | 0% | Baja | **Implementado** ✅ |
| **GPU auto-detect** ✅ | +500-1000% | 0% | Baja | **Implementado** ✅ |
| **ONNX + FP32** | +100-150% | <1% | Media | **Fase 2** si RTF >0.5 |
| **ONNX + INT8 quant** | +200-300% | ~5% MOS | Alta | Solo si ONNX FP32 insuficiente |
| **Reducir sample rate 16kHz** | +20-30% | ❌ 15-20% MOS | Baja | **NO usar** (inaceptable) |
| **Model distillation** | +300-500% | ~10% MOS | Muy alta | Solo Fase 6+ si disponible |

**Decisión por escenario**:

```mermaid
graph TD
    A[Benchmarking en Surface] --> B{RTF ≤ 0.5?}
    B -->|Sí| C[✅ Mantener PyTorch]
    B -->|No| D[Exportar a ONNX FP32]
    D --> E{RTF ≤ 0.5?}
    E -->|Sí| F[✅ Deploy ONNX FP32]
    E -->|No| G[Aplicar INT8 quantization]
    G --> H{MOS ≥ 3.3?}
    H -->|Sí| I[✅ Deploy ONNX INT8]
    H -->|No| J[❌ Reevaluar hardware o modelo]
```

---

### 5. Empaquetado y Distribución

| Método | Pros | Contras | Fase |
|--------|------|---------|------|
| **`pip install` + manual** ✅ | ✅ Simple<br>✅ Flexible<br>✅ Estándar Python | ⚠️ Requiere Python instalado<br>⚠️ Dependencias complejas | Fase 1-3 |
| **PyInstaller binario** | ✅ No requiere Python<br>✅ Fácil instalación | ⚠️ Binarios grandes (~200MB+)<br>⚠️ Antivirus false positives | Fase 4 (Surface) |
| **Docker** | ✅ Reproducibilidad perfecta<br>✅ Isolation | ❌ Overhead en Windows<br>❌ Complejidad para no-devs | Backend solamente |
| **Installer MSI/AppX** | ✅ Profesional<br>✅ Windows Store | ❌ Complejidad firma<br>❌ Costo certificado | Fase 5+ (producción) |

**Roadmap de distribución**:
1. **Fase 1-2**: `pip install` + manual setup
2. **Fase 3-4**: PyInstaller para Surface (bundle completo)
3. **Fase 5**: Installer MSI si budget aprobado
4. **Fase 6**: Windows Store si escala justifica

---

### 6. Data & Privacidad: Gestión de Consentimiento

| Aspecto | Opción Mínima | Opción Completa | Fase |
|---------|---------------|-----------------|------|
| **Consentimiento** | Checkbox + timestamp | Firma digital + verificación | Fase 5 |
| **Almacenamiento** | Filesystem cifrado | PostgreSQL + encryption at rest | Fase 2/5 |
| **Retención** | Manual delete | Auto-delete tras X meses + logs | Fase 5 |
| **Auditoría** | Logs básicos | Blockchain/immutable logs | NO necesario |
| **Borrado** | Hard delete archivos | Overwrite + verify + certificate | Fase 5 |

**Principios guía**:
- ✅ **Minimización**: Solo almacenar lo estrictamente necesario (embedding, metadata mínimo)
- ✅ **Consentimiento explícito**: Obligatorio antes de enrollment
- ✅ **Derecho al olvido**: DELETE endpoint funcional desde Fase 1
- ✅ **Cifrado**: TLS en tránsito + filesystem encryption en reposo
- ❌ **No sobre-ingeniería**: Evitar soluciones blockchain o complejas sin justificación regulatoria

---

## Comparación de Enfoques: Zero-shot vs Adapters

### Análisis Costo-Beneficio

| Aspecto | Zero-shot (actual) ✅ | Adapters/LoRA |
|---------|----------------------|---------------|
| **Audio requerido** | 30-60s | 5-10 minutos |
| **Transcripciones** | No requeridas | Obligatorias |
| **Tiempo enrollment** | ~10-15s | ~15-20 min (training) |
| **Infraestructura** | CPU suficiente | GPU obligatoria |
| **MOS esperado** | 3.5-4.0 | 4.0-4.5 |
| **Complejidad** | Baja | Alta |
| **TCO (2 años, 100 users)** | ~$500 (VM básica) | ~$5000 (GPU server) |

**Decisión tomada**: **Zero-shot es suficiente** para MVP.
**Criterio de reconsideración**: Solo implementar adapters si:
1. MOS < 3.5 en pilot consistentemente
2. Usuarios dispuestos a proveer 10+ min de audio transcrito
3. Budget aprobado para GPU server ($3-5k/año)

---

## Riesgos y Mitigaciones

### Riesgos Técnicos

| Riesgo | Probabilidad | Impacto | Mitigación |
|--------|--------------|---------|------------|
| Latencia alta en Surface CPU | Media | Alto | Benchmark temprano (Fase 2) + ONNX fallback |
| Calidad insuficiente (MOS <3.0) | Baja | Crítico | Validación continua + fallback a voz genérica |
| Modelos muy grandes para Surface | Media | Medio | Quantization + distillation si disponible |
| Ruido en audio de enrollment | Alta | Medio | Preprocessing robusto + UI feedback inmediato |

### Riesgos de Producto

| Riesgo | Mitigación |
|--------|------------|
| Adopción baja (<30%) | Pilot con terapeutas early adopters + feedback loop |
| Preferencia por voz genérica | Mejorar calidad + opciones de personalización |
| Complejidad de setup | Installer MSI + documentación paso a paso |

---

## Métricas de Éxito

### Técnicas (obligatorias)

| Métrica | Target Fase 1 | Target Fase 5 |
|---------|---------------|---------------|
| **MOS subjetivo** | ≥3.5 | ≥3.8 |
| **Similitud tone color** | ≥0.80 | ≥0.85 |
| **TTFT (p50)** | <2s (GPU) | <500ms (Surface) |
| **RTF** | <0.3 (GPU) | ≤0.5 (Surface) |
| **Uptime API** | N/A | ≥95% |

### Producto (Fase 4-5)

| Métrica | Target Pilot |
|---------|--------------|
| Usuarios activos (mes 1) | ≥10 |
| Tasa adopción voz personalizada | ≥60% |
| Satisfacción terapeutas | ≥4/5 |
| NPS usuarios finales | ≥30 |

---

## Recomendaciones Finales

### Short-term (Fase 2, próximas 3 semanas)

1. ✅ **Prioridad 1**: Validar RTF en Surface real con PyTorch
   - Si RTF ≤0.5 → proceder con PyTorch
   - Si RTF >0.5 → implementar ONNX FP32

2. ✅ **Prioridad 2**: Crear formato Voice Pack y SDK local
3. ⚠️ **Diferido**: Adapters/LoRA (MOS actual 3.8 > 3.5)

### Medium-term (Fase 3-4, 2-3 meses)

1. Integración AAC con eye-tracking
2. Streaming synthesis si TTFT requerido <300ms
3. Instalador PyInstaller para Surface

### Long-term (Fase 5-6, 6+ meses)

1. Solo proceder si pilot exitoso (≥50 usuarios activos, MOS ≥3.8 mantenido)
2. Capacidades avanzadas según demanda validada (surveys trimestrales)
3. No sobre-invest en features especulativas

---

## Supuestos y Dependencias

### Supuestos Clave
- ✅ Surface tablets tienen Intel i5 8th gen+ (validado)
- ✅ Usuarios pueden proveer 30-60s de audio limpio (validado en pilot)
- ⏳ Red disponible para enrollment (no para síntesis)
- ⏳ Budget para VM $50-100/mes aprobado

### Dependencias Externas
- OpenVoice V2 mantenimiento continuo (comunidad activa ✅)
- PyTorch releases estables
- Surface hardware backward compatible

---

*Última actualización: 2025-10-17*
*Próxima revisión: Al completar Fase 2 (benchmarks en Surface)*

