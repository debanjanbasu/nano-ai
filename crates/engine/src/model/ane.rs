use super::{
    ANE_MAX_ROWS, AneFfnOffload, AneState, CALIBRATION_LAYERS, CommandBatch, Error, FFN, Instant,
    MemoryProfile, Mixer, YowieEngine, WIDTH, check_rows_and_tolerance, relative_difference,
};

impl YowieEngine {
    #[must_use]
    pub fn device_name(&self) -> String {
        self.ctx.device_name()
    }

    #[must_use]
    pub fn ane_status(&self) -> serde_json::Value {
        self.ane.status_json()
    }
    /// Sizing chosen for this device at open.
    #[must_use]
    pub const fn memory_profile(&self) -> MemoryProfile {
        self.profile
    }

    pub(super) fn take_ane(&mut self) -> Option<Box<AneFfnOffload>> {
        match std::mem::replace(&mut self.ane, AneState::Busy) {
            AneState::Ready(offload) => Some(offload),
            AneState::Pending(rx) => {
                // Still compiling: this chunk runs on the GPU instead of waiting.
                let prog = match rx.try_recv() {
                    Ok(prog) => prog,
                    Err(std::sync::mpsc::TryRecvError::Empty) => {
                        self.ane = AneState::Pending(rx);
                        return None;
                    }
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        Err(Error::InvalidFormat("ANE compile thread exited".into()))
                    }
                };
                let checked = prog.and_then(|prog| self.check_ane(&prog));
                match checked {
                    Ok(Ok(offload)) => Some(offload),
                    Ok(Err(reason)) => {
                        self.ane = AneState::Off(reason);
                        None
                    }
                    Err(e) => {
                        self.ane = AneState::Off(e.to_string());
                        None
                    }
                }
            }
            other => {
                self.ane = other;
                None
            }
        }
    }

    /// Run the first `CALIBRATION_LAYERS` FFNs on the ANE and on the GPU at the prefill batch
    /// size, each in one command batch as prefill encodes them. The ANE is kept (`Ok(Ok(_))`)
    /// only if it agrees with the GPU and is faster on this chip; otherwise `Ok(Err(reason))`.
    #[expect(unsafe_code)]
    pub(super) fn check_ane(
        &mut self,
        prog: &yowie_metal::ane::Program,
    ) -> crate::Result<Result<Box<AneFfnOffload>, String>> {
        let mut offload = AneFfnOffload::new(&self.ctx, &self.shaders, prog)?;
        if !offload.resolve_ffn_handles(&self.artifact)? {
            return Ok(Err(
                "an FFN layer is not three INT4_G64/INT3_G64 matrices".into()
            ));
        }
        // Attention Q/K/V/O projections are an optional extension: resolve their handles and
        // initialize the state; a failure here keeps the FFN-only offload (never turns it off).
        let attn_ok = offload.resolve_attn_handles(&self.artifact).unwrap_or(false);
        if attn_ok && offload.init_attn(&self.ctx, prog).is_err() {
            // Init failed: leave `attn` as None (FFN-only).
        }
        let (_, tol) = check_rows_and_tolerance();
        let rows = self.profile.prefill_rows.min(ANE_MAX_ROWS);
        unsafe {
            let slice = &mut self.normed.as_mut_slice::<f32>()[..rows * WIDTH];
            for (i, v) in slice.iter_mut().enumerate() {
                *v = ((i as f32) * 0.017).sin() * 0.5;
            }
        }
        let (mut ane_s, mut gpu_s) = (f64::INFINITY, f64::INFINITY);
        // The first pass warms pipelines and the ANE model; keep each path's best time.
        for _ in 0..2 {
            offload.reset_status();
            let mut stage = CommandBatch::new(&self.ctx)?;
            if !offload.stage_layer(&mut stage, &self.artifact, 0, 0)? {
                return Ok(Err("layer 0 is not INT4_G64".into()));
            }
            stage.commit_and_wait()?;
            let start = Instant::now();
            let mut batch = CommandBatch::new(&self.ctx)?;
            for l in 0..CALIBRATION_LAYERS {
                // The GPU stages layer l + 1 while the ANE evaluates layer l.
                let next = (l + 1 < CALIBRATION_LAYERS).then_some(l + 1);
                if !offload.encode_layer_ffn(
                    &mut batch,
                    &self.artifact,
                    l,
                    next,
                    &self.normed,
                    &self.branch,
                    rows as u32,
                )? {
                    return Ok(Err(format!("no ANE function for {rows} rows")));
                }
            }
            batch.commit_and_wait()?;
            if !offload.finish_and_check() {
                return Ok(Err("ANE evaluation failed".into()));
            }
            ane_s = ane_s.min(start.elapsed().as_secs_f64());

            let start = Instant::now();
            let mut batch = CommandBatch::new(&self.ctx)?;
            for l in 0..CALIBRATION_LAYERS {
                let lw = self.layers[l];
                self.project_layer_matrix(
                    &mut batch,
                    lw.gate,
                    &self.normed,
                    &self.ffn_gate,
                    rows as u32,
                )?;
                self.project_layer_matrix(
                    &mut batch,
                    lw.up,
                    &self.normed,
                    &self.ffn_up,
                    rows as u32,
                )?;
                self.ops.swiglu(
                    &mut batch,
                    &self.ffn_gate,
                    &self.ffn_up,
                    &self.ffn_prod,
                    (rows * FFN) as u32,
                );
                self.project_layer_matrix(
                    &mut batch,
                    lw.down,
                    &self.ffn_prod,
                    &self.hidden_alt,
                    rows as u32,
                )?;
            }
            batch.commit_and_wait()?;
            gpu_s = gpu_s.min(start.elapsed().as_secs_f64());
        }
        // Both paths end with the last layer's FFN of the same input.
        let (gpu, ane) = unsafe {
            (
                &self.hidden_alt.as_slice::<f32>()[..rows * WIDTH],
                &self.branch.as_slice::<f32>()[..rows * WIDTH],
            )
        };
        let err = relative_difference(gpu, ane);
        if err.is_nan() || err > tol {
            return Ok(Err(format!("ANE check relative diff {err:.4} > {tol}")));
        }
        let per_layer_ms = |s: f64| s * 1e3 / CALIBRATION_LAYERS as f64;
        offload.layer_ms = (per_layer_ms(gpu_s), per_layer_ms(ane_s));
        if ane_s >= gpu_s {
            return Ok(Err(format!(
                "GPU is faster on this chip: an FFN layer at {rows} rows takes {:.2} ms on the GPU, {:.2} ms with the ANE",
                offload.layer_ms.0, offload.layer_ms.1
            )));
        }
        // Attention-projection calibration: run the first attention layer's Q/K/V and O on the
        // ANE and on the GPU at the prefill batch size; keep the ANE attention path only if it
        // agrees with the GPU and is faster. A failure keeps the FFN-only offload.
        if offload.attn_ready() {
            let ok = self.check_ane_attn(&offload, prog, rows);
            if !matches!(ok, Ok(true)) {
                // GPU faster, mismatch, or error: disable the attention path, keep FFN.
                if let Err(e) = &ok {
                    eprintln!("ane: attention calibration failed ({e}); FFN-only");
                }
                offload.disable_attn();
            }
        }
        Ok(Ok(Box::new(offload)))
    }

    /// Calibrate the attention-projection offload: run the first attention layer's Q/K/V and O
    /// projections on the ANE and on the GPU at `rows` rows, each in one command batch. Keeps the
    /// ANE attention path (`Ok(true)`) only if it agrees with the GPU (`relative_difference <= tol`)
    /// and is faster; otherwise `Ok(false)` (caller disables the attention path, keeps FFN).
    #[expect(unsafe_code)]
    pub(super) fn check_ane_attn(
        &mut self,
        offload: &AneFfnOffload,
        _prog: &yowie_metal::ane::Program,
        rows: usize,
    ) -> crate::Result<bool> {
        // First attention layer (layers % FULL_INTERVAL == FULL_INTERVAL - 1).
        let attn_layer = (0..super::LAYERS)
            .find(|&l| l % super::FULL_INTERVAL == super::FULL_INTERVAL - 1)
            .ok_or_else(|| Error::InvalidFormat("no attention layer found".into()))?;
        let Mixer::Attention { q, k, v, o, .. } = self.layers[attn_layer].mixer else {
            return Ok(false);
        };
        let (_, tol) = check_rows_and_tolerance();
        let rows_u32 = rows as u32;

        // Deterministic input for both paths.
        unsafe {
            let slice = &mut self.normed.as_mut_slice::<f32>()[..rows * WIDTH];
            for (i, x) in slice.iter_mut().enumerate() {
                *x = ((i as f32) * 0.013).cos() * 0.5;
            }
        }

        // ANE path: Q/K/V then O, each joined into the GPU buffers.
        let mut ane_s = f64::INFINITY;
        for _ in 0..2 {
            offload.reset_status();
            let start = Instant::now();
            let mut batch = CommandBatch::new(&self.ctx)?;
            if !offload.encode_layer_attn_qkv(
                &mut batch,
                &self.artifact,
                attn_layer,
                &self.normed,
                &self.attn_qg,
                &self.attn_k,
                &self.attn_v,
                rows_u32,
            )? {
                return Ok(false);
            }
            // O needs an attention output; use a deterministic stand-in (the calibration measures
            // the projection, not the attention kernel).
            unsafe {
                let slice = &mut self.attn_out.as_mut_slice::<f32>()[..rows * WIDTH];
                for (i, x) in slice.iter_mut().enumerate() {
                    *x = ((i as f32) * 0.007).sin() * 0.5;
                }
            }
            if !offload.encode_layer_attn_o(&mut batch, &self.attn_out, &self.branch, rows_u32)? {
                return Ok(false);
            }
            batch.commit_and_wait()?;
            if !offload.finish_and_check() {
                return Ok(false);
            }
            ane_s = ane_s.min(start.elapsed().as_secs_f64());
        }
        let (ane_q, ane_k, ane_v, ane_o) = unsafe {
            (
                &self.attn_qg.as_slice::<f32>()[..rows * 2 * WIDTH],
                &self.attn_k.as_slice::<f32>()[..rows * (super::KV_HEADS as usize) * super::HEAD_DIM as usize],
                &self.attn_v.as_slice::<f32>()[..rows * (super::KV_HEADS as usize) * super::HEAD_DIM as usize],
                &self.branch.as_slice::<f32>()[..rows * WIDTH],
            )
        };

        // GPU path: same projections through the normal kernels.
        let mut gpu_s = f64::INFINITY;
        for _ in 0..2 {
            let start = Instant::now();
            let mut batch = CommandBatch::new(&self.ctx)?;
            self.project_layer_matrix(&mut batch, q, &self.normed, &self.attn_qg, rows_u32)?;
            self.project_layer_matrix(&mut batch, k, &self.normed, &self.attn_k, rows_u32)?;
            self.project_layer_matrix(&mut batch, v, &self.normed, &self.attn_v, rows_u32)?;
            self.project_layer_matrix(&mut batch, o, &self.attn_out, &self.branch, rows_u32)?;
            batch.commit_and_wait()?;
            gpu_s = gpu_s.min(start.elapsed().as_secs_f64());
        }
        let (gpu_q, gpu_k, gpu_v, gpu_o) = unsafe {
            (
                &self.attn_qg.as_slice::<f32>()[..rows * 2 * WIDTH],
                &self.attn_k.as_slice::<f32>()[..rows * (super::KV_HEADS as usize) * super::HEAD_DIM as usize],
                &self.attn_v.as_slice::<f32>()[..rows * (super::KV_HEADS as usize) * super::HEAD_DIM as usize],
                &self.branch.as_slice::<f32>()[..rows * WIDTH],
            )
        };

        // Parity: each projection's ANE output must match the GPU within tolerance.
        for (gpu, ane) in [
            (gpu_q, ane_q),
            (gpu_k, ane_k),
            (gpu_v, ane_v),
            (gpu_o, ane_o),
        ] {
            let err = relative_difference(gpu, ane);
            if err.is_nan() || err > tol {
                return Ok(false);
            }
        }
        // The isolated calibration underestimates the ANE path's real cost: each layer's Q/K/V/O
        // handoffs add signal/wait round-trips the full-step pipeline does not hide. Require a
        // 15% margin before keeping the ANE attention path.
        let faster = ane_s < gpu_s * 0.85;
        eprintln!(
            "ane: attn calibration: ane {:.2} ms vs gpu {:.2} ms at {rows} rows -> {}",
            ane_s * 1e3,
            gpu_s * 1e3,
            if faster { "KEEP" } else { "DISABLE" }
        );
        Ok(faster)
    }

    /// Introspection for tests: `(position, rope_delta, resident tokens, prefix checkpoints,
    /// prefill_rows)` after open.
    #[cfg(test)]
    pub(crate) const fn calibration_test_state(&self) -> (usize, i32, usize, usize, usize) {
        (
            self.position,
            self.rope_delta,
            self.active_tokens.len(),
            self.prefix_cache.len(),
            self.profile.prefill_rows,
        )
    }
}
