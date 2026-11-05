# Private archive upload audit

원본 연구·팀 Git 저장소는 수정하지 않는다. 이 Export는 Phase6–12 common code/records와 승인된 reconstruction metadata만 보관한다. 연구 당시 no-Git 기록은 그대로 보존하며, 새 독립 저장소 초기화는 이번 요청에 따른다.

## 포함 및 제외

- 연구 원본에서 텍스트1,541개, 외부 Singapore metadata3개: **총1,544개 원본 파일 복사**. 새 README·도구·라이선스·감사 보고서는 별도다.
- `provenance/source_files.csv`와 `external_metadata.csv`는 source/export 각각 bytes·SHA를 기록한다. 개인 절대 경로·호스트명·GPU UUID만 redaction하고 CSV 수치 셀은 변경하지 않았다.
- 모든 PNG/JPEG/크롭/contact sheet, checkpoint, `.pt` Teacher/feature cache, ZIP, 환경 및 Phase13 이후 전체 제외. 팀 소스·Git 이력도 미복사. 파일별 이유와 크기는 [excluded_files.csv](excluded_files.csv).
- Phase12의 영상 symlink도 명시적으로 제외했다. 검수용 원본 영상 hash만 보관하며8개를 로컬에서 재구성할 수 있다.
- 라이선스: LoMa MIT·VisMatch BSD 고지 포함. 원본 영상·팀 코드의 개인 재배포 권한은 추정하지 않고 제외했다. manifest/GT/matching metadata는 사용자가2026-11-05 **개인 Private 보관 허용**을 확인했다. 공개 전환 허가가 아니다.

## 실제 수행한 검증

| 검사 | 결과/근거 |
|---|---|
|Portable CPU 단위검사|60개 통과: 통계 표본 수·LRU/causality·실패 분해·adapter/gradient·검수/손실|
|원래 경로의 source guards|추가4개 통과. 원본 위치에서 읽기 전용 실행. 휴대 가능한 검사로 표시하지 않음|
|오프라인 결과 재계산|Singapore900개 comparison 및 citya Phase11 2×2 표의 전체 필드 일치|
|Singapore 복구 smoke|k0..4,5쌍/10 JPEG를 원본 source/output SHA와 대조. 원래 harness export의 픽셀 동일성을 인증한 것은 아님|
|검수 영상 복구|4쌍/8개 unique PNG, 기존 검수 입력 bytes와 일치. 로컬 ignored workspace에만 저장|
|실제 UI JavaScript|구문+메모리 DOM load/save/사람 guard/Uncertain 검사 통과. 브라우저 렌더/사람 검수 완료는 아님|
|사람 판정 없음|분석기를 실제 empty input으로 실행. precision은 계속 공란|
|실제 resize 함수 CPU 확인|256→252,512→518. 구형 문서504 설명만 새 최상위 README에서 정정; 원문은 보존|
|50MB·binary·인증정보·서버경로|`precommit_verification.json` 및 최종 staged/committed tree 검사|
|원본·팀 파일/분기 보존|초기 full SHA snapshot과 최종 비교. 팀 `.git` HEAD/index/refs/objects도 파일 bytes 검사|

원본 보존 검사와 Export hash 검증을 구분한다. 기존 `ARTIFACT_SHA256.json`은 원본의 역사적 hash 목록이다. redacted 파일에 그 원본 hash가 그대로 성립한다고 주장하지 않는다. Export 파일의 유효 hash는 새 `provenance`와 `file_inventory.csv`에서 확인한다. 원본 full snapshot과 개인 path binding은 `.export-audit/` 안에만 있으며 Git에서 제외된다.

## 재현 한계

저장 측정의 CPU 분석은 외부 데이터·weights·팀 소스 없이 확인했다. GPU replay는 licensed/authorized external `imatch`+VisMatch/LoMa+data+weights가 필요하며 이 Export에서 다시 실행하지 않았다. 기존 source-identity callback을 archive-only provenance로 연결한 CPU 통계 경로는 현재 GPU runtime이나 과거 모델 출처를 인증하지 않는다.

최종 파일 수·용량·큰 파일 순위는 [payload_size.json](payload_size.json), 파일별 크기/hash는 [file_inventory.csv](file_inventory.csv), import별 소유 경계는 [python_dependencies.csv](python_dependencies.csv). inventory는 자기 자신과 size-report의 hash를 제외해 순환 hash를 피한다.

현재 remote 미지정, push/PR 없음. 개인 Private URL을 실제로 지정하고 owner/visibility를 확인하기 전에는 업로드하지 않는다. Force push와 팀 원격 업로드는 하지 않는다.
