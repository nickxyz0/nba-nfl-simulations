"""Phone-friendly styling for the hosted site. Layout only; nothing here touches the models."""
import streamlit as st

_CSS = """<style>
@media (max-width: 640px) {
  .block-container {padding: 1rem .75rem 3rem !important;}
  h1 {font-size: 1.9rem !important;}
  [data-testid="stMetricValue"] {font-size: 1.45rem !important;}
  [data-testid="stMetricLabel"] p {font-size: .8rem !important; white-space: normal !important;}
  /* team logo columns sit side by side on a phone instead of stacking three rows */
  [data-testid="stHorizontalBlock"]:has(img) {flex-wrap: nowrap !important; gap: .5rem !important;}
  [data-testid="stHorizontalBlock"]:has(img) > [data-testid="stColumn"] {min-width: 0 !important; width: auto !important; flex: 1 1 0 !important;}
  [data-testid="stHorizontalBlock"]:has(img) img {max-width: 72px !important; height: auto !important;}
  [data-testid="stHorizontalBlock"]:has(img) h2, [data-testid="stHorizontalBlock"]:has(img) h3 {font-size: 1rem !important; padding: .25rem 0 !important;}
  [data-testid="stHorizontalBlock"]:has(img) [data-testid="stColumn"]:nth-child(2) h2,
  [data-testid="stHorizontalBlock"]:has(img) [data-testid="stColumn"]:nth-child(2) div[style] {padding-top: 1.2rem !important; font-size: 1.3rem !important;}
  /* the game replay reflows taller on a narrow screen; size its frame to match */
  iframe[title="st.iframe"] {height: var(--replay-phone-height, 900px) !important;}
  [data-testid="stBaseButton-primary"] {width: 100%;}
}
</style>"""


def apply(replay_phone_height=None):
    """Add the phone CSS. replay_phone_height sets the replay frame height on narrow screens."""
    css = _CSS
    if replay_phone_height:
        css = css.replace("var(--replay-phone-height, 900px)", f"{int(replay_phone_height)}px")
    st.markdown(css, unsafe_allow_html=True)
