function [X, gt] = mv_load_dataall(dataname)
    % 通用多视图数据加载函数
    % 支持变量名: data/X, truelabel/y/Y/gt 等
    % 自动转置 cell 中的矩阵并输出标准格式 X, gt

    load(dataname); % 加载 .mat 文件

    % ---- Step 1: 找出特征矩阵 ----
    if exist('data', 'var')
        X = data;
    elseif exist('X', 'var')
        % 某些数据集的 X 是 cell，需要转置每个视图
        if iscell(X)
            X = cellfun(@transpose, X, 'UniformOutput', false)';
        end
    else
        error('No feature variable found (data or X).');
    end
    X = full(X);

    % ---- Step 2: 找出标签变量 ----
    if exist('truelabel', 'var')
        gt = truelabel;
    elseif exist('y', 'var')
        gt = y;
    elseif exist('Y', 'var')
        gt = Y;
    elseif exist('gt', 'var')
        gt = gt; % 已经是 gt 变量
    else
        error('No label variable found (truelabel, y, Y, gt).');
    end

    % ---- Step 3: 如果标签是 cell，取第一个并转为 double ----
    if iscell(gt)
        gt = double(gt{1});
    else
        gt = double(gt);
    end

    % ---- Step 4: 确保标签为列向量 ----
    if size(gt, 1) == 1
        gt = gt';
    end
end
