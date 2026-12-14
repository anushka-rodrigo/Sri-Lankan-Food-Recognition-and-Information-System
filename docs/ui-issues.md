# Streamlit UI issues

Observed in the screenshot captured during photo analysis.

| Priority | Issue | Expected behavior |
| --- | --- | --- |
| High | The workspace dims during inference, making the photo, controls, and progress indicator hard to read. | Keep the workspace readable and indicate which controls are temporarily unavailable. |
| High | Streamlit’s running status is clipped at the top left, above the app title. | Keep framework status clear of the app header and avoid competing with the app’s progress indicator. |
| Medium | “Scanning photo,” “Waiting for analysis,” and “Analyzing 1 of 1” appear at the same time for the active photo. | Use one clear status for the active photo. Reserve “Waiting” for photos still in the queue. |
| Medium | The scan label covers part of an already small preview, while much of the results panel is empty. | Keep the photo visible and place the status beside or below it. |

## Verification notes

Test while the first photo is being analyzed and again after the model is warm. Check desktop and narrow phone layouts for clipping, readability, and a clear distinction between queued and active photos.

## Redesign verification

The app now shows a single active status beneath the uncropped image. Selecting a queued thumbnail shows its waiting state while the active photo number stays in the controls panel. The framework header and cache spinners are hidden. Streamlit's stale component wrapper stays opaque.

Chrome checks covered cold and warm inference, multiple photos, the confidence ranking, the four information tabs at widths from 320 to 1366 px, denied camera access and simulated desktop camera capture. Native phone camera capture still needs physical-device testing.
