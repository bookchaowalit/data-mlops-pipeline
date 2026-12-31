# SPEC-001 สายงาน MLOps อ้างอิง

เกณฑ์รับงานของสิ่งที่ใช้อยู่จริง เขียนย้อนหลัง 2026-12-31 จาก `PRODUCT.md` และการทดสอบที่มี ไม่ได้เพิ่มความต้องการใหม่

ใช้ข้อมูลสังเคราะห์ ไม่ใช่โมเดลที่ใช้งานจริง

## เกณฑ์รับงาน (acceptance criteria)

| ข้อ | ต้องเป็นจริง | พิสูจน์ด้วย |
|---|---|---|
| AC-01 | ผ่านเกณฑ์แล้วก็ยังไม่ขึ้นใช้เองจนกว่าคนจะอนุมัติ | `infra/tests/mlops/mlops_pipeline_test.py`: "test_baseline_passes_with_immutable_artifact_but_promotion_blocked" |
| AC-02 | คะแนนต่ำกว่าเกณฑ์ถูกรายงาน | `infra/tests/mlops/mlops_pipeline_test.py`: "test_threshold_failure_is_reported" |
| AC-03 | ไม่มีแหล่งข้อมูลต้องหยุด | `infra/tests/mlops/mlops_pipeline_test.py`: "test_missing_dataset_source_fails_closed" |
| AC-04 | ชุดข้อมูลมีรุ่นและลายนิ้วมือของแหล่ง | `infra/tests/mlops/mlops_pipeline_test.py`: "test_dataset_bundle_has_version_and_source_hashes" |
| AC-05 | ข้อมูลฝึกที่ผิดรูปแบบถูกปฏิเสธ | `infra/tests/mlops/model_test.py`: "test_invalid_training_data_is_rejected" |
| AC-06 | ข้อมูลที่ไม่เปลี่ยนไม่ถูกเตือนว่าเพี้ยน | `infra/tests/mlops/monitor_test.py`: "test_identical_distributions_have_zero_psi_and_pass" |
| AC-07 | ความแม่นยำคิดจากแถวที่มีคำตอบจริงเท่านั้น | `infra/tests/mlops/monitor_test.py`: "test_accuracy_uses_only_labelled_rows" |

## นอกขอบเขต

การให้บริการสาธารณะ และการใช้ข้อมูลจริง
