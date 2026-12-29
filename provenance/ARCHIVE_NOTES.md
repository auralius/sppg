# Consolidation notes — 24 December 2026

Private archival consolidation of the supplied SPPG(3).zip and historical v15, v19, v20, recorder/screenshot/confidence packages, saved paper, and synthesis example. This is not a new validated experimental release.

## Model identity

- Active B-1009 header SHA-256: 593a4d028d4faede3c77d981e4bc8a4f1fd81bf20ecb0e43f1e75b2336a13051.
- Alternate D-1009 header SHA-256: 71f53621242c5e3bea955c363162aacb86fdfe274d8322e99dddec2eec304b62.
- Active golden header exactly matches v20 B-1009.
- Original screenshot firmware.bin contains the 10,304 parameter bytes of B-1009 at offset 3462, and does not contain D-1009's parameter byte sequence.
- The original firmware manifest was stale (synthetic starter and incorrect scales). It is retained as original-stale-firmware-manifest.json. The active manifest is the exact B-1009 manifest.

## Organization

- Supplied main.bak became src/main.cpp (SD recorder) unchanged. Supplied main-screen-dump.cpp became variants/paper-screenshot/main.cpp unchanged. Original compiled screenshot binary/ELF/map/bootloader/partitions are separate.
- Excluded regenerable PlatformIO cache/objects and generated .vscode files (see excluded-generated-files.txt). Dependency versions documented.
- Original training/ moved into training/v18-real-finetuning with all internal paths retained. training(2).zip was byte-identical to that subset and not duplicated. sppg-new-training had two additional legacy review files; the 15 other public-data files already exist.
- Original v15/v19/v20 archive contents retained in separate experiment roots; original v20 code and results shared two byte-identical audit files.
- Original root README and TRAINING.md preserved here. Updated root README corrects model identity; TRAINING.md has a new guide above unchanged historical text. Earlier docs may describe old development stages.
- Paper and synthetic example preserved unchanged; separately saved paper PDF included. No original upload was modified.

## Open items

- Confirm whether B-1009 (10% augmentation) remains frozen or D-1009 (50% augmentation) is intended. Both candidates preserved, no silent replacement.
- Reconcile manuscript's 50% filter augmentation and no-prewarping descriptions with exact firmware/model eventually used.
- No actual logit CSV in supplied archive: capture independent annotated continuous recordings using the recorder.
- No new ESP32 build, flash, training run or physiological validation was performed. Golden-vector exactness verifies numerical outputs only.

The raw PPG recordings in data-examples/ were collected from the __repository maintainer__ and are voluntarily shared for research and educational purposes. Files obtained from public databases remain subject to their respective original licensing and redistribution terms, which should be reviewed before distributing the full archive.
