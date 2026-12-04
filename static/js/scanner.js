/* SmartBiz Scanner: compression, webcam, OCR extract + manual fallback, materials tags, bulk mode */

document.addEventListener("DOMContentLoaded", () => {
  const MAX_DIMENSION = 1600;
  const JPEG_QUALITY = 0.85;

  const state = {
    frontBlob: null,
    backBlob: null,
    frontDataUrl: null,
    backDataUrl: null,
    ocrResult: null,
    activeCameraSide: "front",
    stream: null,
    duplicateAction: "none",
    mergeContactId: "",
    materialTags: [],
  };

  const stepCapture = document.getElementById("stepCapture");
  const stepReview = document.getElementById("stepReview");
  const extractBtn = document.getElementById("extractBtn");
  const backToCaptureBtn = document.getElementById("backToCaptureBtn");
  const discardScanBtn = document.getElementById("discardScanBtn");
  const reviewForm = document.getElementById("reviewForm");
  const saveAndViewBtn = document.getElementById("saveAndViewBtn");
  const saveAndNextBtn = document.getElementById("saveAndNextBtn");
  const httpsWarning = document.getElementById("httpsWarning");
  const todayScanCount = document.getElementById("todayScanCount");

  const materialTagInput = document.getElementById("materialTagInput");
  const materialTagsContainer = document.getElementById("materialTagsContainer");

  const webcamModalEl = document.getElementById("webcamModal");
  const webcamModal = webcamModalEl ? new bootstrap.Modal(webcamModalEl) : null;
  const webcamVideo = document.getElementById("webcamVideo");
  const snapPhotoBtn = document.getElementById("snapPhotoBtn");

  const isSecureContext =
    window.isSecureContext ||
    location.hostname === "localhost" ||
    location.hostname === "127.0.0.1";

  if (!isSecureContext && httpsWarning) {
    httpsWarning.classList.remove("d-none");
  }

  // Material Tag Input Helpers
  function renderMaterialTags() {
    if (!materialTagsContainer) return;
    const esc = window.SmartBiz.escapeHtml;
    materialTagsContainer.innerHTML = state.materialTags
      .map(
        (tag, idx) => `
      <span class="badge bg-primary-subtle text-primary border border-primary-subtle d-inline-flex align-items-center gap-1 px-2 py-2">
        ${esc(tag)}
        <button type="button" class="btn-close" style="font-size: 0.6rem;" aria-label="Remove ${esc(tag)}" data-idx="${idx}"></button>
      </span>`
      )
      .join("");

    materialTagsContainer.querySelectorAll(".btn-close").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.materialTags.splice(Number(btn.dataset.idx), 1);
        renderMaterialTags();
      });
    });
  }

  function addMaterialTag(raw) {
    const clean = (raw || "").trim().replace(/,+$/, "");
    if (!clean) return;
    if (!state.materialTags.some((t) => t.toLowerCase() === clean.toLowerCase())) {
      state.materialTags.push(clean);
      renderMaterialTags();
    }
  }

  if (materialTagInput) {
    materialTagInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === ",") {
        e.preventDefault();
        addMaterialTag(materialTagInput.value);
        materialTagInput.value = "";
      }
    });
    materialTagInput.addEventListener("change", () => {
      if (materialTagInput.value.trim()) {
        addMaterialTag(materialTagInput.value);
        materialTagInput.value = "";
      }
    });
  }

  // Image Compression (max 1600px, JPEG 0.85 Blob)
  async function compressImageFile(fileOrBlob) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      const url = URL.createObjectURL(fileOrBlob);
      img.onload = () => {
        URL.revokeObjectURL(url);
        let { width, height } = img;
        const longest = Math.max(width, height);
        if (longest > MAX_DIMENSION) {
          const scale = MAX_DIMENSION / longest;
          width = Math.round(width * scale);
          height = Math.round(height * scale);
        }
        const canvas = document.createElement("canvas");
        canvas.width = width;
        canvas.height = height;
        canvas.getContext("2d").drawImage(img, 0, 0, width, height);
        canvas.toBlob(
          (blob) => {
            if (!blob) {
              reject(new Error("Image compression failed."));
              return;
            }
            resolve({ blob, dataUrl: canvas.toDataURL("image/jpeg", JPEG_QUALITY) });
          },
          "image/jpeg",
          JPEG_QUALITY
        );
      };
      img.onerror = () => {
        URL.revokeObjectURL(url);
        reject(new Error("Could not read selected image file."));
      };
      img.src = url;
    });
  }

  async function handleSelectedFile(side, file) {
    if (!file) return;
    try {
      const { blob, dataUrl } = await compressImageFile(file);
      if (blob.size > 5 * 1024 * 1024) {
        window.SmartBiz.showToast("Compressed image still exceeds 5 MB limit.", "danger");
        return;
      }
      if (side === "front") {
        state.frontBlob = blob;
        state.frontDataUrl = dataUrl;
      } else {
        state.backBlob = blob;
        state.backDataUrl = dataUrl;
      }
      updateSidePreview(side, dataUrl);
      extractBtn.disabled = !state.frontBlob;
    } catch (err) {
      window.SmartBiz.showToast(err.message || "Invalid image.", "danger");
    }
  }

  function updateSidePreview(side, dataUrl) {
    const previewWrap = document.getElementById(`${side}PreviewWrap`);
    const previewImg = document.getElementById(`${side}PreviewImg`);
    const emptyWrap = document.getElementById(`${side}EmptyWrap`);
    if (dataUrl) {
      previewImg.src = dataUrl;
      previewWrap.classList.remove("d-none");
      emptyWrap.classList.add("d-none");
    } else {
      previewImg.src = "";
      previewWrap.classList.add("d-none");
      emptyWrap.classList.remove("d-none");
    }
  }

  function clearSide(side) {
    if (side === "front") {
      state.frontBlob = null;
      state.frontDataUrl = null;
    } else {
      state.backBlob = null;
      state.backDataUrl = null;
    }
    const fileInput = document.getElementById(`${side}FileInput`);
    const camInput = document.getElementById(`${side}CameraInput`);
    if (fileInput) fileInput.value = "";
    if (camInput) camInput.value = "";
    updateSidePreview(side, null);
    extractBtn.disabled = !state.frontBlob;
  }

  function resetScannerForNextCard() {
    clearSide("front");
    clearSide("back");
    state.ocrResult = null;
    state.duplicateAction = "none";
    state.mergeContactId = "";
    state.materialTags = [];
    renderMaterialTags();
    if (reviewForm) reviewForm.reset();
    document.querySelectorAll(".category-checkbox").forEach((cb) => (cb.checked = false));
    document.getElementById("ocrFallbackAlert").classList.add("d-none");
    document.getElementById("duplicateWarningBox").classList.add("d-none");
    const conflictBox = document.getElementById("conflictWarningBox");
    if (conflictBox) conflictBox.classList.add("d-none");
    const addPhones = document.getElementById("additionalPhonesNote");
    if (addPhones) addPhones.classList.add("d-none");
    document.querySelectorAll("[id^='warn_']").forEach((el) => {
      el.textContent = "";
      el.classList.add("d-none");
    });
    stepReview.classList.add("d-none");
    stepCapture.classList.remove("d-none");
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  ["front", "back"].forEach((side) => {
    const fileInput = document.getElementById(`${side}FileInput`);
    const camInput = document.getElementById(`${side}CameraInput`);
    const dropzone = document.getElementById(`${side}Dropzone`);
    const retakeBtn = document.getElementById(`${side}RetakeBtn`);
    const webcamBtn = document.getElementById(`${side}WebcamBtn`);

    if (fileInput) fileInput.addEventListener("change", (e) => handleSelectedFile(side, e.target.files[0]));
    if (camInput) camInput.addEventListener("change", (e) => handleSelectedFile(side, e.target.files[0]));
    if (retakeBtn) retakeBtn.addEventListener("click", () => clearSide(side));

    if (dropzone) {
      dropzone.addEventListener("click", (e) => {
        if (e.target.closest("button, label, input")) return;
        fileInput.click();
      });
      dropzone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropzone.classList.add("dragover");
      });
      dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
      dropzone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropzone.classList.remove("dragover");
        if (e.dataTransfer.files && e.dataTransfer.files[0]) {
          handleSelectedFile(side, e.dataTransfer.files[0]);
        }
      });
    }

    if (webcamBtn) webcamBtn.addEventListener("click", () => openWebcam(side));
  });

  async function openWebcam(side) {
    state.activeCameraSide = side;
    if (!isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      window.SmartBiz.showToast("Webcam requires HTTPS or localhost. Use file upload.", "warning");
      document.getElementById(`${side}FileInput`).click();
      return;
    }
    try {
      state.stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment", width: { ideal: 1600 }, height: { ideal: 1000 } },
        audio: false,
      });
      webcamVideo.srcObject = state.stream;
      webcamModal.show();
    } catch (err) {
      window.SmartBiz.showToast("Camera permission denied. Falling back to file upload.", "warning");
      document.getElementById(`${side}FileInput`).click();
    }
  }

  function stopWebcam() {
    if (state.stream) {
      state.stream.getTracks().forEach((t) => t.stop());
      state.stream = null;
    }
    if (webcamVideo) webcamVideo.srcObject = null;
  }

  if (webcamModalEl) webcamModalEl.addEventListener("hidden.bs.modal", stopWebcam);

  if (snapPhotoBtn) {
    snapPhotoBtn.addEventListener("click", () => {
      if (!webcamVideo.videoWidth) return;
      const canvas = document.createElement("canvas");
      canvas.width = webcamVideo.videoWidth;
      canvas.height = webcamVideo.videoHeight;
      canvas.getContext("2d").drawImage(webcamVideo, 0, 0);
      canvas.toBlob(
        async (blob) => {
          webcamModal.hide();
          await handleSelectedFile(state.activeCameraSide, blob);
        },
        "image/jpeg",
        JPEG_QUALITY
      );
    });
  }

  if (extractBtn) {
    extractBtn.addEventListener("click", async () => {
      if (!state.frontBlob || extractBtn.disabled) return;
      extractBtn.disabled = true;
      const fd = new FormData();
      fd.append("front_image", state.frontBlob, "front.jpg");
      if (state.backBlob) fd.append("back_image", state.backBlob, "back.jpg");

      window.SmartBiz.showLoading("Scanning visiting card...");
      const phaseTimer = setTimeout(() => {
        window.SmartBiz.showLoading("Extracting contact details...");
      }, 450);
      try {
        const resp = await fetch("/scanner/extract", {
          method: "POST",
          headers: { "X-CSRFToken": window.SmartBiz.getCsrfToken() },
          body: fd,
        });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.error || "Failed to validate uploaded image.");

        state.ocrResult = data;
        populateReviewForm(data);
        stepCapture.classList.add("d-none");
        stepReview.classList.remove("d-none");
        window.scrollTo({ top: 0, behavior: "smooth" });
      } catch (err) {
        window.SmartBiz.showToast(err.message || "Upload error.", "danger");
      } finally {
        clearTimeout(phaseTimer);
        extractBtn.disabled = !state.frontBlob;
        window.SmartBiz.hideLoading();
      }
    });
  }

  if (backToCaptureBtn) {
    backToCaptureBtn.addEventListener("click", () => {
      stepReview.classList.add("d-none");
      stepCapture.classList.remove("d-none");
    });
  }

  if (discardScanBtn) {
    discardScanBtn.addEventListener("click", () => {
      resetScannerForNextCard();
      window.SmartBiz.showToast("Scan discarded. Ready for next card.", "info");
    });
  }

  function populateReviewForm(data) {
    const fallbackAlert = document.getElementById("ocrFallbackAlert");
    const fallbackMsg = document.getElementById("ocrFallbackMsg");
    const status = data.extraction_status || (data.ocr_failed ? "ocr_failed" : "success");
    const statusMsg = data.status_message || data.warning || "";

    fallbackAlert.classList.remove("alert-info", "alert-warning", "alert-danger", "alert-success", "d-none");
    if (status === "ocr_failed") {
      fallbackAlert.classList.add("alert-danger");
      fallbackMsg.textContent = statusMsg || "OCR extraction failed. Please enter the supplier details manually.";
    } else if (status === "partial") {
      fallbackAlert.classList.add("alert-warning");
      fallbackMsg.textContent = statusMsg || "Text extracted, but some fields could not be identified automatically.";
    } else if (statusMsg) {
      fallbackAlert.classList.add("alert-success");
      fallbackMsg.textContent = statusMsg;
    } else {
      fallbackAlert.classList.add("d-none");
    }

    const threshold = data.confidence_threshold || 0.6;
    const fields = data.fields || {};

    document.getElementById("reviewFrontPreview").src = state.frontDataUrl || "";
    const backPreview = document.getElementById("reviewBackPreview");
    if (state.backDataUrl) {
      backPreview.src = state.backDataUrl;
      backPreview.classList.remove("d-none");
    } else {
      backPreview.classList.add("d-none");
    }

    const fieldNames = [
      "company_name",
      "primary_contact_person",
      "designation",
      "primary_mobile",
      "secondary_contact_person",
      "secondary_mobile",
      "landline",
      "gst_number",
      "email",
      "website",
      "full_address",
      "city",
      "district",
      "state",
      "pin_code",
      "equipment_supplied",
    ];

    fieldNames.forEach((name) => {
      const input = document.getElementById(`field_${name}`);
      const badge = document.getElementById(`conf_${name}`);
      const warnEl = document.getElementById(`warn_${name}`);
      if (!input) return;

      const info = fields[name] || {
        value: "",
        confidence: 0,
        validation_status: "not_detected",
        validation_reason: "",
        source: "front",
      };
      input.value = info.value || "";
      input.classList.remove("low-confidence-input", "is-invalid");

      if (warnEl) {
        if (info.validation_reason && (info.validation_status === "invalid" || info.validation_status === "uncertain" || info.validation_status === "needs_manual_review")) {
          warnEl.textContent = info.validation_reason;
          warnEl.classList.remove("d-none");
        } else {
          warnEl.textContent = "";
          warnEl.classList.add("d-none");
        }
      }

      if (badge) {
        const vStatus = info.validation_status || (info.value ? "valid" : "not_detected");
        if (!info.value || vStatus === "not_detected") {
          badge.textContent = "Not found";
          badge.className = "badge text-bg-secondary confidence-badge";
          badge.title = "Not detected on card";
        } else {
          const ocrPct = Math.round(((info.ocr_confidence ?? info.confidence) || 0) * 100);
          const mlVal = info.ml_confidence || 0;
          const mlPct = Math.round(mlVal * 100);
          const isInvalid = vStatus === "invalid";
          const isWarn =
            vStatus === "uncertain" ||
            vStatus === "needs_manual_review" ||
            ((info.ocr_confidence ?? info.confidence) || 0) < threshold ||
            (mlVal > 0 && mlVal < threshold);
          const scorePart = mlVal > 0 ? `OCR ${ocrPct}% · ML ${mlPct}%` : `OCR ${ocrPct}%`;
          const statusLabel = isInvalid
            ? `Invalid · ${scorePart}`
            : vStatus === "needs_manual_review"
            ? `Review · ${scorePart}`
            : vStatus === "uncertain"
            ? `Uncertain · ${scorePart}`
            : scorePart;
          badge.textContent = `${statusLabel} (${info.source || "front"})`;
          badge.title = `OCR: ${ocrPct}% | ML: ${mlVal > 0 ? mlPct + "%" : "N/A"} | Status: ${vStatus}`;
          badge.className = `badge confidence-badge ${
            isInvalid ? "text-bg-danger" : isWarn ? "text-bg-warning" : "text-bg-success"
          }`;
          if (isInvalid) input.classList.add("is-invalid");
          else if (isWarn) input.classList.add("low-confidence-input");
        }
      }
    });

    // Front/Back conflicts
    const conflictBox = document.getElementById("conflictWarningBox");
    const conflictList = document.getElementById("conflictList");
    const conflicts = data.conflicts || {};
    if (conflictBox && conflictList) {
      const keys = Object.keys(conflicts);
      if (keys.length) {
        const esc = window.SmartBiz.escapeHtml;
        conflictList.innerHTML = keys
          .map((k) => {
            const pair = conflicts[k] || [];
            return `<li><strong>${esc(k.replace(/_/g, " "))}:</strong> Front="${esc(pair[0]?.value || "")}" vs Back="${esc(pair[1]?.value || "")}"</li>`;
          })
          .join("");
        conflictBox.classList.remove("d-none");
      } else {
        conflictBox.classList.add("d-none");
        conflictList.innerHTML = "";
      }
    }

    // Additional detected numbers
    const addPhonesBox = document.getElementById("additionalPhonesNote");
    const addPhonesText = document.getElementById("additionalPhonesText");
    const extraPhones = data.additional_phones || [];
    if (addPhonesBox && addPhonesText) {
      if (extraPhones.length) {
        addPhonesText.textContent = extraPhones.join(", ");
        addPhonesBox.classList.remove("d-none");
      } else {
        addPhonesBox.classList.add("d-none");
        addPhonesText.textContent = "";
      }
    }

    // Dev-only OCR Debug Inspector
    if (data.debug) {
      const origImg = document.getElementById("debugOrigFront");
      const procImg = document.getElementById("debugProcFront");
      const frontImgs = data.debug.debug_images?.front || {};
      if (origImg && frontImgs.original) {
        origImg.src = frontImgs.original;
        origImg.classList.remove("d-none");
      }
      if (procImg && frontImgs.processed) {
        procImg.src = frontImgs.processed;
        procImg.classList.remove("d-none");
      }
      const linesEl = document.getElementById("debugOcrLines");
      if (linesEl) {
        linesEl.textContent = JSON.stringify(
          { passes: data.debug.pass_comparison, lines: data.debug.ocr_lines },
          null,
          2
        );
      }
      const valEl = document.getElementById("debugValidationJson");
      if (valEl) valEl.textContent = JSON.stringify(data.debug.fields, null, 2);
      const mergedEl = document.getElementById("debugMergedJson");
      if (mergedEl) mergedEl.textContent = JSON.stringify(data.debug.structured, null, 2);
    }

    // Materials tags
    state.materialTags = [...(data.suggested_materials || [])];
    renderMaterialTags();

    // Categories checkboxes
    const selectedCats = new Set(data.category_ids || []);
    document.querySelectorAll(".category-checkbox").forEach((cb) => {
      cb.checked = selectedCats.has(cb.value);
    });

    document.getElementById("rawTextFront").textContent = data.raw_text?.front || "(none)";
    document.getElementById("rawTextBack").textContent = data.raw_text?.back || "(none)";
    renderDuplicates(data.duplicates || []);
  }

  function renderDuplicates(duplicates) {
    const box = document.getElementById("duplicateWarningBox");
    const list = document.getElementById("duplicateList");
    state.duplicateAction = "none";
    state.mergeContactId = "";

    if (!duplicates.length) {
      box.classList.add("d-none");
      list.innerHTML = "";
      return;
    }

    const esc = window.SmartBiz.escapeHtml;
    const newComp = document.getElementById("field_company_name")?.value || "—";
    const newPhone = document.getElementById("field_primary_mobile")?.value || "—";
    const newGst = document.getElementById("field_gst_number")?.value || "—";

    box.classList.remove("d-none");
    list.innerHTML = duplicates
      .map((dup) => {
        const c = dup.contact;
        return `
          <div class="border rounded p-2 mb-2 bg-white">
            <div class="d-flex justify-content-between align-items-center flex-wrap gap-2 mb-2">
              <span class="badge text-bg-danger">${esc(dup.reason)} (${Math.round(dup.score * 100)}%)</span>
              <button type="button" class="btn btn-sm btn-outline-primary merge-btn" data-id="${esc(c.id)}">
                Update Existing Supplier
              </button>
            </div>
            <div class="row g-2 small">
              <div class="col-md-6">
                <div class="text-muted fw-semibold">Existing Record</div>
                <div><strong>${esc(c.company_name || "—")}</strong> (${esc(c.primary_contact_person || "—")})</div>
                <div>${esc(c.primary_mobile || "—")} &middot; ${esc(c.gst_number || "No GST")}</div>
              </div>
              <div class="col-md-6 border-start">
                <div class="text-muted fw-semibold">New Scanned</div>
                <div><strong>${esc(newComp)}</strong></div>
                <div>${esc(newPhone)} &middot; ${esc(newGst)}</div>
              </div>
            </div>
          </div>`;
      })
      .join("");

    list.querySelectorAll(".merge-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.duplicateAction = "merged";
        state.mergeContactId = btn.dataset.id;
        list.querySelectorAll(".merge-btn").forEach((b) => {
          b.classList.remove("btn-primary");
          b.classList.add("btn-outline-primary");
          b.textContent = "Update Existing Supplier";
        });
        btn.classList.remove("btn-outline-primary");
        btn.classList.add("btn-primary");
        btn.textContent = "Selected for Update";
        window.SmartBiz.showToast("Will update the selected existing supplier on save.", "info");
      });
    });

    const saveAnywayBtn = document.getElementById("saveAnywayBtn");
    if (saveAnywayBtn) {
      saveAnywayBtn.onclick = () => {
        state.duplicateAction = "saved_anyway";
        state.mergeContactId = "";
        window.SmartBiz.showToast("Marked as Save Anyway.", "info");
      };
    }

    const cancelDupBtn = document.getElementById("cancelDuplicateBtn");
    if (cancelDupBtn) {
      cancelDupBtn.onclick = () => resetScannerForNextCard();
    }
  }

  async function submitConfirmedSupplier(mode) {
    if (!state.frontBlob) {
      window.SmartBiz.showToast("Front card image is missing.", "danger");
      return;
    }

    if (materialTagInput && materialTagInput.value.trim()) {
      addMaterialTag(materialTagInput.value);
      materialTagInput.value = "";
    }

    const fd = new FormData(reviewForm);
    fd.append("front_image", state.frontBlob, "front.jpg");
    if (state.backBlob) fd.append("back_image", state.backBlob, "back.jpg");
    fd.append("materials_json", JSON.stringify(state.materialTags));
    fd.append("duplicate_action", state.duplicateAction);
    fd.append("merge_contact_id", state.mergeContactId);

    if (state.ocrResult) {
      fd.append("ocr_engine", state.ocrResult.engine || "rapidocr");
      fd.append("raw_text_front", state.ocrResult.raw_text?.front || "");
      fd.append("raw_text_back", state.ocrResult.raw_text?.back || "");
      fd.append("extracted_json", JSON.stringify(state.ocrResult.fields || {}));
      fd.append("avg_confidence", String(state.ocrResult.avg_confidence || 0));
    }

    if (saveAndViewBtn) saveAndViewBtn.disabled = true;
    if (saveAndNextBtn) saveAndNextBtn.disabled = true;
    window.SmartBiz.showLoading("Saving supplier details...");
    try {
      const resp = await fetch("/scanner/confirm", {
        method: "POST",
        headers: { "X-CSRFToken": window.SmartBiz.getCsrfToken() },
        body: fd,
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Failed to save supplier.");

      if (todayScanCount && data.today_scans_count !== undefined) {
        todayScanCount.textContent = String(data.today_scans_count);
      }

      window.SmartBiz.showToast("Supplier saved successfully!", "success");
      if (mode === "next") {
        resetScannerForNextCard();
      } else {
        window.location.href = data.redirect_url;
      }
    } catch (err) {
      window.SmartBiz.showToast(err.message || "Error saving supplier.", "danger");
    } finally {
      if (saveAndViewBtn) saveAndViewBtn.disabled = false;
      if (saveAndNextBtn) saveAndNextBtn.disabled = false;
      window.SmartBiz.hideLoading();
    }
  }

  if (saveAndViewBtn) saveAndViewBtn.addEventListener("click", () => submitConfirmedSupplier("view"));
  if (saveAndNextBtn) saveAndNextBtn.addEventListener("click", () => submitConfirmedSupplier("next"));
});
