clear; clc;


addpath('./cal_funcs')
addpath('./funcs')
addpath('./dataset')


nei_num = 7; 
alpha   = 1; 
thK     = nei_num / 2; 
lyMAX   = 5; 
tol     = 1e-4;

dtname1 = {'BBCSport'};

for i = 1:numel(dtname1)

    dtname = dtname1{i}; 
    
    % ===== 数据加载 =====
    [X, gt] = mv_load_dataall(dtname);
    [X, gt] = order_data(X, gt');
    gt = gt';

    n  = size(X{1}, 2);
    nv = size(X, 2);
    K  = length(unique(gt));

    % ===== 归一化 + PCA =====
    for nv_idx = 1:nv

        for idx = 1:n
            sample = X{nv_idx}(:, idx);
            X{nv_idx}(:, idx) = sample ./ max(1e-12, norm(sample));
        end

        switch dtname
            case 'BBCSport'
                new_dim = 500;
            otherwise
                new_dim = [];
        end

        if ~isempty(new_dim)
            [eigen_vector, ~] = f_pca(X{nv_idx}, new_dim);
            X{nv_idx} = eigen_vector' * X{nv_idx};
        end
    end

    repNum = 10;

    % ===== 加载邻接矩阵 =====
    filenamee = [dtname, 'An.mat'];
    load(filenamee, 'An', 'normA');

    % ===== 参数设置 =====
    switch dtname
        case 'BBCSport'
            para1.lambda = 0.1; para1.eta = 0.01; para1.rhoo = 0.01; para1.beta = 0.01; para1.s = 10;
            para2.lambda = 0.01;   para2.eta = 0.1; para2.rhoo = 0.01; para2.beta = 0.01; para2.s = 1;
    end

    % ===== 算法循环 =====
    algs = {'MVJSSC', 'NEMVJSSC'};

    for a = 1:numel(algs)

        tic

        switch algs{a}

            case 'MVJSSC'
                [Zn, iter] = MVJSSC(X, para1.beta, para1.lambda, para1.rhoo, para1.s, para1.eta, tol, 200);

            case 'NEMVJSSC'
                [Zn, iter] = NEMVJSSC(X, normA, para2.beta, para2.lambda, para2.rhoo, para2.s, para2.eta, tol, 200);

        end

        Z = gen_adj_mat_ang(Zn, alpha);

        % ===== 聚类评估 =====
        result_tmp = zeros(repNum, 6);

        for rep_idx = 1:repNum
            pre_labels = new_spectral_clustering(Z, K);
            [acc, nmi, purity, fmeasure, ri, ari] = mycalc(gt, pre_labels);
            result_tmp(rep_idx, :) = [acc, nmi, purity, fmeasure, ri, ari];
        end

        elapsed_time = toc;

        mean_metrics = mean(result_tmp);
        std_metrics  = std(result_tmp);

        % ===== 输出 =====
        fprintf('%s on %s:\n', algs{a}, dtname);
        disp(mean_metrics);

    end
end