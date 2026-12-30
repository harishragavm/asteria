import { useCallback, useEffect, useRef, useState } from 'react';

export const MAX_RECORDING_MS = 60000;

const PREFERRED_MIME_TYPES = [
  'audio/webm;codecs=opus',
  'audio/webm',
  'audio/ogg;codecs=opus',
  'audio/ogg',
  'audio/mp4'
];

export function negotiateAudioMimeType(mediaRecorderClass = null) {
  const Recorder =
    mediaRecorderClass || (typeof window !== 'undefined' ? window.MediaRecorder : null);
  if (!Recorder || typeof Recorder.isTypeSupported !== 'function') {
    return '';
  }
  for (const mime of PREFERRED_MIME_TYPES) {
    try {
      if (Recorder.isTypeSupported(mime)) {
        return mime;
      }
    } catch {
      // Ignore probe error and test next container MIME
    }
  }
  return '';
}

export function formatRecordingDuration(ms = 0) {
  const totalSec = Math.max(0, Math.floor(Number(ms || 0) / 1000));
  const mins = String(Math.floor(totalSec / 60)).padStart(2, '0');
  const secs = String(totalSec % 60).padStart(2, '0');
  return `${mins}:${secs}`;
}

export function mapMicrophoneError(err) {
  const name = String(err?.name || '');
  if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
    return 'Microphone permission was denied. Allow mic access in your browser settings or type below.';
  }
  if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
    return 'No microphone was detected on this device. You can still type your message below.';
  }
  if (name === 'NotReadableError' || name === 'TrackStartError') {
    return 'Microphone is busy or unavailable in another application. Close other audio apps or type below.';
  }
  if (name === 'SecurityError') {
    return 'Microphone access requires HTTPS or localhost.';
  }
  return 'Could not start microphone recording. Please retry or type below.';
}

function stopMediaStream(stream) {
  if (!stream || typeof stream.getTracks !== 'function') return;
  for (const track of stream.getTracks()) {
    try {
      track.stop();
    } catch {
      // Ignore track stop failure
    }
  }
}

/**
 * Focused microphone audio recorder for Phase 3.0 Voice Input Bridge.
 * Handles explicit start/stop/cancel and cleans up hardware tracks cleanly.
 */
export function useAudioRecorder({
  maxDurationMs = MAX_RECORDING_MS,
  mediaDevices = undefined,
  MediaRecorderCtor = undefined
} = {}) {
  const [isRecording, setIsRecording] = useState(false);
  const [durationMs, setDurationMs] = useState(0);
  const [micError, setMicError] = useState(null);

  const recorderRef = useRef(null);
  const streamRef = useRef(null);
  const chunksRef = useRef([]);
  const mimeRef = useRef('audio/webm');
  const timerRef = useRef(null);
  const startedAtRef = useRef(0);
  const resolveStopRef = useRef(null);
  const cancelledRef = useRef(false);

  const clearTimer = useCallback(() => {
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
  }, []);

  const cleanupHardware = useCallback(() => {
    clearTimer();
    stopMediaStream(streamRef.current);
    streamRef.current = null;
    recorderRef.current = null;
    setIsRecording(false);
  }, [clearTimer]);

  useEffect(() => {
    return () => {
      cancelledRef.current = true;
      if (recorderRef.current && recorderRef.current.state !== 'inactive') {
        try {
          recorderRef.current.stop();
        } catch {
          // Ignore unmount stop error
        }
      }
      cleanupHardware();
    };
  }, [cleanupHardware]);

  const stopRecording = useCallback(() => {
    const active = recorderRef.current;
    if (!active || active.state === 'inactive') {
      cleanupHardware();
      return Promise.resolve(null);
    }
    return new Promise((resolve) => {
      resolveStopRef.current = resolve;
      try {
        active.stop();
      } catch {
        resolveStopRef.current = null;
        cleanupHardware();
        setMicError('Recording failed while stopping the microphone.');
        resolve(null);
      }
    });
  }, [cleanupHardware]);

  const cancelRecording = useCallback(() => {
    cancelledRef.current = true;
    const active = recorderRef.current;
    if (resolveStopRef.current) {
      resolveStopRef.current(null);
      resolveStopRef.current = null;
    }
    if (active && active.state !== 'inactive') {
      try {
        active.stop();
      } catch {
        // Ignore stop errors during cancel
      }
    }
    chunksRef.current = [];
    cleanupHardware();
    setDurationMs(0);
  }, [cleanupHardware]);

  const startRecording = useCallback(
    async ({ onAutoStop = null } = {}) => {
      setMicError(null);
      setDurationMs(0);
      chunksRef.current = [];
      cancelledRef.current = false;

      const resolvedDevices =
        mediaDevices !== undefined
          ? mediaDevices
          : typeof navigator !== 'undefined'
            ? navigator.mediaDevices
            : null;
      const Recorder =
        MediaRecorderCtor !== undefined
          ? MediaRecorderCtor
          : typeof window !== 'undefined'
            ? window.MediaRecorder
            : null;

      if (!resolvedDevices?.getUserMedia || typeof Recorder !== 'function') {
        const msg = 'Voice recording is not supported in this browser. Please type your message below.';
        setMicError(msg);
        return false;
      }

      let stream;
      try {
        stream = await resolvedDevices.getUserMedia({ audio: true });
      } catch (err) {
        setMicError(mapMicrophoneError(err));
        return false;
      }

      let recorder;
      const preferredMime = negotiateAudioMimeType(Recorder);
      try {
        recorder = preferredMime ? new Recorder(stream, { mimeType: preferredMime }) : new Recorder(stream);
      } catch {
        stopMediaStream(stream);
        setMicError('Unable to initialize audio recorder for this device.');
        return false;
      }

      streamRef.current = stream;
      recorderRef.current = recorder;
      mimeRef.current = recorder.mimeType || preferredMime || 'audio/webm';
      startedAtRef.current = Date.now();
      setIsRecording(true);

      recorder.ondataavailable = (evt) => {
        if (evt?.data && evt.data.size > 0) {
          chunksRef.current.push(evt.data);
        }
      };

      recorder.onerror = () => {
        const resolver = resolveStopRef.current;
        resolveStopRef.current = null;
        chunksRef.current = [];
        cleanupHardware();
        setMicError('Audio recording encountered a device error. Please retry or type below.');
        resolver?.(null);
      };

      recorder.onstop = () => {
        const resolver = resolveStopRef.current;
        resolveStopRef.current = null;
        const wasCancelled = cancelledRef.current;
        const collected = chunksRef.current;
        const finalMime = recorder.mimeType || mimeRef.current || 'audio/webm';
        const elapsedMs = Math.max(0, Date.now() - startedAtRef.current);
        chunksRef.current = [];
        cleanupHardware();

        if (wasCancelled) {
          resolver?.(null);
          return;
        }

        const blob = new Blob(collected, { type: finalMime });
        if (!blob || blob.size === 0) {
          setMicError('Recorded audio was empty. Please speak clearly and try again.');
          resolver?.(null);
          return;
        }

        const result = { blob, mimeType: finalMime, durationMs: elapsedMs };
        if (resolver) {
          resolver(result);
        } else if (typeof onAutoStop === 'function') {
          onAutoStop(result);
        }
      };

      timerRef.current = setInterval(() => {
        const elapsed = Date.now() - startedAtRef.current;
        setDurationMs(elapsed);
        if (elapsed >= maxDurationMs && recorderRef.current?.state === 'recording') {
          clearTimer();
          try {
            recorderRef.current.stop();
          } catch {
            // Handled via onerror
          }
        }
      }, 200);

      try {
        recorder.start(250);
        return true;
      } catch {
        cleanupHardware();
        setMicError('Failed to start recording audio.');
        return false;
      }
    },
    [MediaRecorderCtor, cleanupHardware, clearTimer, maxDurationMs, mediaDevices]
  );

  const clearMicError = useCallback(() => setMicError(null), []);

  return {
    isRecording,
    durationMs,
    micError,
    startRecording,
    stopRecording,
    cancelRecording,
    clearMicError
  };
}
