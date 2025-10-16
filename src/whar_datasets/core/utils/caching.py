from pathlib import Path
import shutil
from typing import Dict, List
import numpy as np
import pandas as pd
from tqdm import tqdm


def cache_samples(
    samples_dir: Path,
    window_metadata: pd.DataFrame,
    samples: Dict[str, List[np.ndarray]],
) -> None:
    # delete windowing directory if it exists
    if samples_dir.exists():
        # Be resilient to concurrent deletions or partial caches
        try:
            shutil.rmtree(samples_dir, ignore_errors=True)
        except Exception:
            # As a fallback, attempt best-effort cleanup per entry
            try:
                for p in samples_dir.glob("**/*"):
                    try:
                        if p.is_file() or p.is_symlink():
                            p.unlink(missing_ok=True)  # py3.8+: emulate with try/except if needed
                    except Exception:
                        pass
                # Remove empty directories bottom-up
                for p in sorted((x for x in samples_dir.glob("**/*") if x.is_dir()), key=lambda x: len(str(x)), reverse=True):
                    try:
                        p.rmdir()
                    except Exception:
                        pass
                samples_dir.rmdir()
            except Exception:
                # Last resort: leave as-is; subsequent mkdir will reuse/overwrite
                pass

    # create samples directory if it does not exist
    samples_dir.mkdir(parents=True, exist_ok=True)

    # loop over index of window index
    loop = tqdm(window_metadata["window_id"])
    loop.set_description("Caching samples")

    # save samples
    for window_id in loop:
        assert isinstance(window_id, str)
        sample_path = samples_dir / f"sample_{window_id}.npy"
        np.save(sample_path, np.array(samples[window_id], dtype=object))


def cache_windows(
    windows_dir: Path, window_metadata: pd.DataFrame, windows: Dict[str, pd.DataFrame]
) -> None:
    # delete windowing directory if it exists
    if windows_dir.exists():
        shutil.rmtree(windows_dir)

    # create windowing directory if it does not exist
    windows_dir.mkdir(parents=True, exist_ok=True)

    # loop over index of window index
    loop = tqdm(window_metadata["window_id"])
    loop.set_description("Caching windows")

    # save windows
    for window_id in loop:
        assert isinstance(window_id, str)
        window_path = windows_dir / f"window_{window_id}.parquet"
        windows[window_id].to_parquet(window_path, index=False)


def cache_window_metadata(metadata_dir: Path, window_metadata: pd.DataFrame) -> None:
    # create directories if do not exist
    metadata_dir.mkdir(parents=True, exist_ok=True)

    # define window index path
    window_metadata_path = metadata_dir / "window_metadata.parquet"

    # save window index
    window_metadata.to_parquet(window_metadata_path, index=True)


def cache_common_format(
    metadata_dir: Path,
    sessions_dir: Path,
    activity_metadata: pd.DataFrame,
    session_metadata: pd.DataFrame,
    sessions: Dict[int, pd.DataFrame],
) -> None:
    # delete sessions directory if it exists
    if sessions_dir.exists():
        shutil.rmtree(sessions_dir)

    # create directories if do not exist
    metadata_dir.mkdir(parents=True, exist_ok=True)
    sessions_dir.mkdir(parents=True, exist_ok=True)

    # define paths
    activity_metadata_path = metadata_dir / "activity_metadata.parquet"
    session_metadata_path = metadata_dir / "session_metadata.parquet"

    # save activity and session index
    activity_metadata.to_parquet(activity_metadata_path, index=True)
    session_metadata.to_parquet(session_metadata_path, index=True)

    # loop over sessions
    loop = tqdm(session_metadata["session_id"])
    loop.set_description("Caching sessions")

    # save sessions
    for session_id in loop:
        assert isinstance(session_id, int)
        session_path = sessions_dir / f"session_{session_id}.parquet"
        sessions[session_id].to_parquet(session_path, index=False)
