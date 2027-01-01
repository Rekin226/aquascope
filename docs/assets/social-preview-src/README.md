# Social preview source

`card.html` renders `../social-preview.png` (1280x640), the image uploaded under the repo's Settings > Social preview.

- `globe.png`: a capture of the live Explorer (centred on Africa; gauges, flood layers and map labels turned off).
- `Manrope.ttf`: [Manrope](https://github.com/googlefonts/manrope), SIL Open Font License 1.1.

Re-render after editing:

```bash
google-chrome --headless=new --hide-scrollbars --window-size=1280,640 \
  --force-device-scale-factor=1 --screenshot=../social-preview.png card.html
```
