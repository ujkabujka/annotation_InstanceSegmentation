# Image geometry and reconstruction

Coordinates use original decoded pixels with origin at top left and y increasing downward. Preserve the same EXIF orientation convention across the editor and inference. A panel polygon defines an axis-aligned crop domain. Its bounding box origin is $(x_0,y_0)$.

## Interactive panel refinement

For an original of size $W \times H$ and a bounded SAM input of size $w \times h$, map a click in original pixels to $(xw/W,yh/H)$ after undoing the view transform. Multiply output contour coordinates by $(W/w,H/h)$ and round to original pixels. Both axes use the actual resized dimensions. The preview image itself stays at original resolution.

For a polygon seed, SAM resizes the input to $u \times v$ inside a 1024-square canvas and pads on the right and bottom. In the 256-square decoder grid, rasterize the polygon at $(xu/(4W),yv/(4H))$. Assign logits of $+5$ inside and $-5$ outside. Later clicks use the selected prediction's low-resolution logits directly.

Tolerance mode uses closed Douglas–Peucker approximation in original pixels. Vertex-count mode repeatedly removes the vertex with the smallest absolute triangle area formed with its neighbours, updating adjacent areas after each removal. It retains at least three vertices in contour order. Both modes start from the unsimplified contour. The preview rejects degenerate and out-of-bounds results. Review the outline for unwanted shortcuts across concave edges.

## Tiling

For a box axis of length $D$, tile width $P=512$, nominal overlap $O=128$ and stride $S=P-O=384$,

$$N=1+\lceil\max(0,D-P)/S\rceil.$$

Local starts are $s_i=\min(iS,\max(0,D-P))$. For 1000 pixels this gives 0, 384 and 488. Anchoring the last tile increases its overlap. Clamp the translated tile origin to the original image extent. Replicate boundary pixels only when the entire image axis is shorter than 512. Ignore padding in reconstruction. Pixel $(u,v)$ in a tile at $(a,b)$ maps to $(a+u,b+v)$.

## Semantic reconstruction

For a package returning background and hole probabilities in $[1,2,512,512]$ order, tile $i$ contributes $p_i(u,v)=P_i[0,1,v,u]$. For two logits $z_0,z_1$ with softmax configured, $p_i=1/(1+\exp(z_0-z_1))$. Apply no additional activation to probabilities.

Use a positive separable Hann window. For $k$ between 0 and 511,

$$h(k)=\tfrac12(1-\cos(2\pi k/511)),\qquad w(u,v)=\max(0.01,h(u)h(v)).$$

Accumulate probabilities and weights in two rolling float32 buffers. Tiles arrive in nondecreasing order of their top row. Before a new tile row starts at $y$, all pixels above $y$ have received their final contribution. Normalize those rows, emit the thresholded bytes and retain the overlap. The final flush covers the remaining rows. For image width $W$ and height $H$, the two accumulation buffers require $8W\min(512,H)$ bytes and the output mask requires $WH$ bytes. At a covered pixel $q$,

$$p(q)=\frac{\sum_i w_i(q)p_i(q)}{\sum_i w_i(q)}.$$

Uncovered pixels stay zero. A probability of 0.8 with weight 0.75 and 0.4 with weight 0.25 gives 0.7. Apply $p\ge t$ only after blending. Extract external contours. For nonzero moment $m_{00}$, retain the complete contour if $(m_{10}/m_{00},m_{01}/m_{00})$ lies inside or on the panel. Approximation tolerance is the smaller of one pixel and 0.5% of contour perimeter. Zero-area contours cannot form editable polygons.

## Display transforms

For zoom $z$, viewport translation $d$ and a counterclockwise view rotation $R$ in downward-positive screen coordinates, $c=zRq+d$ and $q=R^T(c-d)/z$. One quarter turn maps $(x,y)$ to $(y,-x)$ before translation. Zoom at cursor $c$ preserves $q$ using $d'=c-z'Rq$, subject to scroll bounds. Landscape images default to three counterclockwise turns (90° clockwise), mapping $(x,y)$ to $(-y,x)$ before translation. Store the angle modulo 360 per image. Only the view rotates. Use the rotated bounding box for navigator scale and guided review, and invert the view transform for clicks. Automatic SAM handles its own resize and inverse internally.

Guided review uses the rotated bounds of the image or panel bounding box. At zoom $z$ (1, 2, 4 or 8), for viewport extent $V$ and bound length $D$, use $T=\min(D,\max(1,(V-20)/z))$ to leave space for scrollbars. Use $1+\lceil(D-T)/(0.85T)\rceil$ positions and clamp the last start to $D-T$. Alternate row direction. Save bounds, tile size, zoom, current index and the highest visited position per image. Invert the display rotation to paint visited areas on the navigator. This grid is independent of inference tiles.
