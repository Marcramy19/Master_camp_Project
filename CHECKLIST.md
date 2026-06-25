# Wild Dump Prevention - Requirements Checklist

## Level 1: Basic (Must Have)
- [ ] **Web Platform:** Image upload form (JPG/PNG validation).
- [ ] **Storage:** Physical storage in a dedicated folder + DB path.
- [ ] **Display & Annotation:** Show image + "Full/Empty" buttons.
- [ ] **Database:** Store path, date, annotation, and basic metadata.
- [ ] **Basic Features:** File size (`os.path.getsize`), Dimensions (Pillow), Avg Color (RGB).
- [ ] **Basic Rules:** Hardcoded conditional rules (e.g., if size > X and color < Y -> Full).
- [ ] **Basic Dashboard:** Total images, % Full vs Empty (Matplotlib or basic Chart.js).

## Level 2: Intermediate (Should Have)
- [ ] **Advanced Features:** Contrast, Edge detection (OpenCV/Canny), Color Variance.
- [ ] **Configurable Rules:** UI to add/delete rules dynamically (saved in DB).
- [ ] **Interactive Dashboard:** Chart.js dynamic graphs, filters, Zone/Location tracking.
- [ ] **ML Integration:** Train a model (RF/SVM) using extracted features.
- [ ] **UX Improvements:** AJAX annotation (no reload), multi-upload, delete button.

## Level 3: Advanced (Could Have)
- [ ] **Performance:** Image compression, async upload, pagination, DB indexing.
- [ ] **Data Validation:** Check for missing values or inconsistent annotations.
- [ ] **Real-time Indicators:** WebSockets/AJAX for live dashboard updates.
- [ ] **Multilingual:** FR/EN language switcher.

---

## Risk Mitigation (From Évaluation des risques_final.pdf)
- [ ] **Risk 1 (Poor Image Quality):** Add upload preview and minimum dimension checks.
- [ ] **Risk 2 (Hard to define rules):** Provide the configurable Rules Manager UI.
- [ ] **Risk 3 (Tech limits/Slowness):** Implement file size limits, image compression, and cleanup tools.
- [ ] **Risk 4 (Incomplete Data):** Make Zone/Location fields mandatory in the upload form.
- [ ] **Risk 5 (Variable Skills):** Provide clear README and modular code structure.
- [ ] **Risk 6 (External Libs):** Use `requirements.txt` with pinned versions.
- [ ] **Risk 7 (Manual Errors):** Allow users to modify/undo annotations (AJAX buttons).

---

## Green IT & Eco-Conception
- [ ] **Storage:** Delete unused images, compress uploads.
- [ ] **Transport:** Use AJAX to reduce full page reloads (saves bandwidth).
- [ ] **Algorithm:** Extract features only once upon upload, cache results in DB.
- [ ] **UX:** Lightweight Bootstrap interface (low battery drain on mobile).

---

## Deliverables & Evaluation Criteria
- [ ] **Code:** Complete Flask app (Backend + Frontend).
- [ ] **Database:** Structured SQLite DB with images and annotations.
- [ ] **Report:** 
  - [ ] Project structure & Feature extraction logic.
  - [ ] Classification rules logic.
  - [ ] Screenshots of all main features.
  - [ ] Risk assessment & Green IT justification.
- [ ] **Results (Crucial for 5 pts):**
  - [ ] Accuracy, Precision, Recall metrics.
  - [ ] Confusion Matrix.
  - [ ] Explainability (Why did the model fail on background clutter?).
  - [ ] Zone-based risk mapping.
- [ ] **Demo:** 5-min smooth walkthrough of Upload -> Annotate -> Rules -> Dashboard -> ML.