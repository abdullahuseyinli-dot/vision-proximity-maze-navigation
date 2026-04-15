function out = plot_maze_from_csv_matlab(csvPath, varargin)
    % plot_maze_from_csv_matlab  Reconstruct a maze from pose + multi‑ultrasonic CSV.
    %
    % Outputs (struct 'out'):
    %   out.pngHits      - hits-only PNG
    %   out.pngFull      - path + rays + hits (+ headings) PNG
    %   out.pngDensity   - (optional) 2-D hit density PNG
    %   out.pngOcc       - (optional) occupancy-grid PNG
    %   out.capsUsed     - per-sensor robust caps used (meters)
    %   out.xlims, ylims - axes limits used
    %
    % Required CSV columns (meters/radians):
    %   x, y, theta,
    %   r_front_kf, r_fl_kf, r_fr_kf, r_left_kf, r_right_kf
    %
    % Logic:
    %   - Use only the relevant columns (pose + KF ranges, 5 sensors).
    %   - Per-sensor robust clipping: cap = min(95th percentile, hardCap=2.8 m).
    %   - Sensor bearings: front=0°, FL=+45°, FR=−45°, left=+90°, right=−90°.
    %   - (A) Hits-only scatter from all sensors.
    %   - (B) Path + downsampled front rays + all hits (+ optional yaw arrows).
    %   - (C) Optional: hit-density heatmap (2-D histogram).
    %   - (D) Optional: occupancy grid via inverse-sensor model (Bresenham + log-odds).
    
    % ---------- parameters ----------
    p = inputParser;
    addParameter(p,'HardCap',2.8);              % max allowed distance after robust cap
    addParameter(p,'Percentile',95);            % robust cap percentile
    addParameter(p,'RayStride',25);             % draw every Nth front ray
    addParameter(p,'QuiverStride',50);          % draw heading arrows every Nth pose
    addParameter(p,'QuiverLen',0.20);           % arrow length in meters
    addParameter(p,'MakeDensity',true);         % write density heatmap
    addParameter(p,'DensityCell',0.05);         % 2-D hist cell size [m]
    addParameter(p,'MakeOccupancy',true);       % write occupancy grid
    addParameter(p,'GridRes',0.03);             % occupancy resolution [m/cell]
    addParameter(p,'OccStride',10);             % integrate every Nth measurement to keep it fast
    addParameter(p,'LoOcc',1.6);                % log-odds increments
    addParameter(p,'LoFree',-0.8);
    addParameter(p,'LoMin',-4.0);
    addParameter(p,'LoMax', 4.0);
    parse(p,varargin{:});
    o = p.Results;
    
    % ---------- load ----------
    T = readtable(csvPath);
    x   = T.x;           y   = T.y;          yaw = T.theta;
    cols = struct('front',"r_front_kf", 'fl',"r_fl_kf", 'fr',"r_fr_kf", ...
                  'left',"r_left_kf", 'right',"r_right_kf");
    
    % ---------- per-sensor robust clipping ----------
    maxCap = o.HardCap;
    [r_front, cap_front] = robustClip(T.(cols.front), maxCap, o.Percentile);
    [r_fl,    cap_fl   ] = robustClip(T.(cols.fl   ), maxCap, o.Percentile);
    [r_fr,    cap_fr   ] = robustClip(T.(cols.fr   ), maxCap, o.Percentile);
    [r_left,  cap_left ] = robustClip(T.(cols.left ), maxCap, o.Percentile);
    [r_right, cap_right] = robustClip(T.(cols.right), maxCap, o.Percentile);
    
    capsUsed = struct('front',cap_front,'front_left',cap_fl,'front_right',cap_fr, ...
                      'left',cap_left,'right',cap_right);
    
    % ---------- sensor angles (rad) ----------
    a.front = 0;
    a.front_left = pi/4;
    a.front_right = -pi/4;
    a.left = pi/2;
    a.right = -pi/2;
    
    % ---------- endpoints ----------
    hits = struct();
    [hits.front.xe, hits.front.ye] = endpoints(x,y,yaw,r_front,a.front);
    [hits.front_left.xe, hits.front_left.ye] = endpoints(x,y,yaw,r_fl,a.front_left);
    [hits.front_right.xe, hits.front_right.ye] = endpoints(x,y,yaw,r_fr,a.front_right);
    [hits.left.xe, hits.left.ye]   = endpoints(x,y,yaw,r_left,a.left);
    [hits.right.xe, hits.right.ye] = endpoints(x,y,yaw,r_right,a.right);
    
    % ---------- axis limits from valid hits ----------
    allxe = [hits.front.xe; hits.front_left.xe; hits.front_right.xe; hits.left.xe; hits.right.xe];
    allye = [hits.front.ye; hits.front_left.ye; hits.front_right.ye; hits.left.ye; hits.right.ye];
    valid = isfinite(allxe) & isfinite(allye);
    if any(valid)
        pad = 0.15;
        xlims = [min(allxe(valid))-pad, max(allxe(valid))+pad];
        ylims = [min(allye(valid))-pad, max(allye(valid))+pad];
    else
        pad = 0.15;
        xlims = [min(x)-pad, max(x)+pad];
        ylims = [min(y)-pad, max(y)+pad];
    end
    
    [folder, base] = fileparts(csvPath);
    pngHits = fullfile(folder, [base '_maze_hits.png']);
    pngFull = fullfile(folder, [base '_maze_full.png']);
    
    %% ---------- (A) hits-only ----------
    fig1 = figure('Visible','on'); clf; hold on; grid on; axis equal
    scatter(hits.front.xe,       hits.front.ye,       6, '.','DisplayName','Front hits');
    scatter(hits.front_left.xe,  hits.front_left.ye,  6, '.','DisplayName','Front-left hits');
    scatter(hits.front_right.xe, hits.front_right.ye, 6, '.','DisplayName','Front-right hits');
    scatter(hits.left.xe,        hits.left.ye,        6, '.','DisplayName','Left hits');
    scatter(hits.right.xe,       hits.right.ye,       6, '.','DisplayName','Right hits');
    xlabel('x [m]'); ylabel('y [m]');
    title('Maze reconstruction (hits only)');
    xlim(xlims); ylim(ylims);
    legend('Location','best');
    try exportgraphics(fig1,pngHits,'Resolution',300); catch, saveas(fig1,pngHits); end
    
    %% ---------- (B) path + downsampled rays + hits (+ headings) ----------
    fig2 = figure('Visible','on'); clf; hold on; grid on; axis equal
    plot(x,y,'-','LineWidth',1.2,'DisplayName','Path');
    
    % Downsampled front rays
    rf = r_front;
    xef = hits.front.xe; yef = hits.front.ye;
    idx = 1:o.RayStride:numel(x);
    firstRay = true;
    for k = idx
        if isfinite(rf(k))
            if firstRay
                plot([x(k) xef(k)], [y(k) yef(k)], '-', 'LineWidth',0.25, 'DisplayName','Rays');
                firstRay = false;
            else
                plot([x(k) xef(k)], [y(k) yef(k)], '-', 'LineWidth',0.25);
            end
        end
    end
    
    % Hits (all sensors)
    plot(hits.front.xe,       hits.front.ye,       '.', 'MarkerSize',6, 'DisplayName','Front hits');
    plot(hits.front_left.xe,  hits.front_left.ye,  '.', 'MarkerSize',6, 'DisplayName','Front-left hits');
    plot(hits.front_right.xe, hits.front_right.ye, '.', 'MarkerSize',6, 'DisplayName','Front-right hits');
    plot(hits.left.xe,        hits.left.ye,        '.', 'MarkerSize',6, 'DisplayName','Left hits');
    plot(hits.right.xe,       hits.right.ye,       '.', 'MarkerSize',6, 'DisplayName','Right hits');
    
    % Heading arrows (quiver)
    qidx = 1:o.QuiverStride:numel(x);
    u = o.QuiverLen * cos(yaw(qidx));
    v = o.QuiverLen * sin(yaw(qidx));
    quiver(x(qidx), y(qidx), u, v, 0, 'AutoScale','off');
    
    xlabel('x [m]'); ylabel('y [m]');
    title('Maze reconstruction (path + rays + hits + headings)');
    legend('Location','best');
    xlim(xlims); ylim(ylims);
    try exportgraphics(fig2,pngFull,'Resolution',300); catch, saveas(fig2,pngFull); end
    
    %% ---------- (C) optional hit-density heatmap ----------
    pngDensity = '';
    if o.MakeDensity && any(valid)
        xb = xlims(1):o.DensityCell:xlims(2);
        yb = ylims(1):o.DensityCell:ylims(2);
        [H,~,~] = histcounts2(allxe(valid), allye(valid), xb, yb);
        fig3 = figure('Visible','on'); clf; hold on; axis equal
        imagesc([xlims(1) xlims(2)],[ylims(1) ylims(2)], H'); axis xy
        grid on; xlabel('x [m]'); ylabel('y [m]');
        title('Hit density heatmap (2D histogram)');
        xlim(xlims); ylim(ylims);
        pngDensity = fullfile(folder, [base '_maze_density.png']);
        try exportgraphics(fig3,pngDensity,'Resolution',300); catch, saveas(fig3,pngDensity); end
    end
    
    %% ---------- (D) optional occupancy grid via inverse sensor model ----------
    pngOcc = '';
    if o.MakeOccupancy && any(valid)
        % Grid extents & resolution
        x0 = xlims(1); x1 = xlims(2);
        y0 = ylims(1); y1 = ylims(2);
        nx = ceil((x1 - x0) / o.GridRes);
        ny = ceil((y1 - y0) / o.GridRes);
        lo = zeros(ny, nx, 'single');
    
        sensorNames = {'front','front_left','front_right','left','right'};
        R = struct('front',r_front,'front_left',r_fl,'front_right',r_fr,'left',r_left,'right',r_right);
    
        for k = 1:o.OccStride:numel(x)
            for s = 1:numel(sensorNames)
                name = sensorNames{s};
                r = R.(name);
                if ~isfinite(r(k)), continue; end
                xe = hits.(name).xe(k); ye = hits.(name).ye(k);
                if ~(isfinite(xe) && isfinite(ye)), continue; end
    
                [ix0,iy0] = world2grid(x(k), y(k), x0, y0, o.GridRes);
                [ix1,iy1] = world2grid(xe, ye, x0, y0, o.GridRes);
                if ~inside(ix0,iy0,nx,ny) || ~inside(ix1,iy1,nx,ny), continue; end
    
                cells = bresenham(ix0, iy0, ix1, iy1);   % [N x 2], 1-based
                if size(cells,1) < 1, continue; end
                freeCells = cells(1:end-1, :);
                occCell   = cells(end, :);
    
                if ~isempty(freeCells)
                    ind = sub2ind([ny,nx], freeCells(:,2), freeCells(:,1));
                    lo(ind) = max(o.LoMin, min(o.LoMax, lo(ind) + o.LoFree));
                end
                ind = sub2ind([ny,nx], occCell(2), occCell(1));
                lo(ind) = max(o.LoMin, min(o.LoMax, lo(ind) + o.LoOcc));
            end
        end
    
        pocc = 1 ./ (1 + exp(-lo));    % log-odds -> probability
    
        fig4 = figure('Visible','on'); clf; axis equal
        imagesc([x0 x1],[y0 y1], pocc'); axis xy; grid on;
        xlabel('x [m]'); ylabel('y [m]');
        title(sprintf('Occupancy Grid (res=%.0f mm)', o.GridRes*1000));
        xlim(xlims); ylim(ylims);
        pngOcc = fullfile(folder, [base '_maze_occ.png']);
        try exportgraphics(fig4,pngOcc,'Resolution',300); catch, saveas(fig4,pngOcc); end
    end
    
    % ---------- pack outputs ----------
    out = struct();
    out.pngHits    = pngHits;
    out.pngFull    = pngFull;
    out.pngDensity = pngDensity;
    out.pngOcc     = pngOcc;
    out.capsUsed   = capsUsed;
    out.xlims      = xlims;
    out.ylims      = ylims;
    
    % ---- brief console summary (useful for your report) ----
    fprintf('Caps used (m): front=%.3f, fl=%.3f, fr=%.3f, left=%.3f, right=%.3f\n', ...
        cap_front,cap_fl,cap_fr,cap_left,cap_right);
    fprintf('Saved: %s\n       %s\n', pngHits, pngFull);
    if ~isempty(pngDensity), fprintf('       %s\n', pngDensity); end
    if ~isempty(pngOcc),     fprintf('       %s\n', pngOcc);     end
    end
    
    % ===== helpers =====
    function [r, cap] = robustClip(r, hardCap, pct)
        r(~isfinite(r) | r<=0) = NaN;
        mask = isfinite(r) & r < (hardCap + 0.15);  % ignore likely saturations ~3.0 m
        if any(mask)
            q = prctile(r(mask), pct);
            cap = min(q, hardCap);
        else
            cap = hardCap;
        end
        r(r > cap) = NaN;
    end
    
    function [xe, ye] = endpoints(x, y, yaw, r, alpha)
        xe = x + r .* cos(yaw + alpha);
        ye = y + r .* sin(yaw + alpha);
        bad = ~isfinite(r);
        xe(bad) = NaN; ye(bad) = NaN;
    end
    
    function [ix, iy] = world2grid(xw, yw, x0, y0, res)
        ix = floor((xw - x0) / res) + 1;
        iy = floor((yw - y0) / res) + 1;
    end
    
    function tf = inside(ix, iy, nx, ny)
        tf = ix>=1 && ix<=nx && iy>=1 && iy<=ny;
    end
    
    function cells = bresenham(ix0, iy0, ix1, iy1)
        % Integer Bresenham from (ix0,iy0) to (ix1,iy1), returns [N x 2] [ix,iy] (1-based).
        dx = abs(ix1 - ix0);
        dy = abs(iy1 - iy0);
        sx = sign(ix1 - ix0); if sx==0, sx = 0; end
        sy = sign(iy1 - iy0); if sy==0, sy = 0; end
        err = dx - dy;
        x = ix0; y = iy0;
        cells = zeros(dx+dy+1, 2); k = 1;
        while true
            cells(k,:) = [x y];
            if x==ix1 && y==iy1, break; end
            e2 = 2*err;
            if e2 > -dy, err = err - dy; x = x + sx; end
            if e2 <  dx, err = err + dx; y = y + sy; end
            k = k + 1;
        end
        cells = cells(1:k,:);
    end
    
    