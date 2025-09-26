package com.example.libcluster;

import weka.clusterers.EM;
import weka.clusterers.SimpleKMeans;
import weka.core.Instance;
import weka.core.Instances;

import javax.swing.*;
import java.nio.file.Path;
import java.util.*;

public class App {
    public static void main(String[] args) throws Exception {
        // Netlib fallback (cho ARM/M1)
        System.setProperty("com.github.fommil.netlib.BLAS", "com.github.fommil.netlib.F2jBLAS");
        System.setProperty("com.github.fommil.netlib.LAPACK", "com.github.fommil.netlib.F2jLAPACK");
        System.setProperty("com.github.fommil.netlib.ARPACK", "com.github.fommil.netlib.F2jARPACK");

        String input = "./sample_data";
        int k = 8, minWords = 5, wordsToKeep = 2000, minTermFreq = 3, ngramMax = 1;
        boolean launchUI = false, fast = false, skipEm = false, skipHier = false;
        String exportCsv = null;

        // CLI parse
        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--input": input = args[++i]; break;
                case "--k": k = Integer.parseInt(args[++i]); break;
                case "--min-words": minWords = Integer.parseInt(args[++i]); break;
                case "--ui": launchUI = true; break;
                case "--fast": fast = true; break;
                case "--skip-em": skipEm = true; break;
                case "--skip-hier": skipHier = true; break;
                case "--words-to-keep": wordsToKeep = Integer.parseInt(args[++i]); break;
                case "--min-term-freq": minTermFreq = Integer.parseInt(args[++i]); break;
                case "--ngram-max": ngramMax = Integer.parseInt(args[++i]); break;
                case "--export-csv": exportCsv = args[++i]; break;
            }
        }
        if (fast) { skipEm = true; skipHier = true; wordsToKeep = Math.min(wordsToKeep, 1000); }

        // Load dataset
        System.out.println("[1/4] Loading text from: " + input);
        TextDataset ds = TextDataset.fromFolder(Path.of(input), minWords);
        Instances tfidf = ds.toTfidfInstances(wordsToKeep, minTermFreq, ngramMax);

        int n = tfidf.numInstances();
        if (n == 0) { System.err.println("No docs loaded!"); return; }
        if (k > n) k = Math.max(1, n);

        // Fit clusterers
        System.out.println("[2/4] Clustering...");
        SimpleKMeans kmeans = new SimpleKMeans();
        kmeans.setNumClusters(k);
        kmeans.setPreserveInstancesOrder(true);
        kmeans.setSeed(42);
        kmeans.buildClusterer(tfidf);

        int[] a = new int[n], b = new int[n], c = new int[n];
        for (int i = 0; i < n; i++) a[i] = kmeans.clusterInstance(tfidf.instance(i));

        if (!skipEm) {
            EM em = new EM(); em.setNumClusters(k); em.buildClusterer(tfidf);
            for (int i = 0; i < n; i++) b[i] = em.clusterInstance(tfidf.instance(i));
        } else Arrays.fill(b, -1);

        if (!skipHier) {
            weka.clusterers.HierarchicalClusterer hcl = new weka.clusterers.HierarchicalClusterer();
            hcl.setNumClusters(k); hcl.setOptions(new String[]{"-L","AVERAGE"}); hcl.buildClusterer(tfidf);
            for (int i = 0; i < n; i++) c[i] = hcl.clusterInstance(tfidf.instance(i));
        } else Arrays.fill(c, -1);

        // Ensemble
        int[] ensemble = EnsembleClustering.majorityVote(a, b, c);

        System.out.println("[3/4] Result preview:");
        Map<Integer,Integer> counts = new HashMap<>();
        for (int label: ensemble) counts.put(label, counts.getOrDefault(label,0)+1);
        counts.forEach((cl,num) -> System.out.printf("  Cluster %d -> %d docs%n", cl,num));

        // Top terms
        printTopTerms(kmeans, tfidf, 10);

        // Silhouette
        double sil = silhouette(tfidf, a);
        System.out.printf("Silhouette (cosine, KMeans labels): %.3f%n", sil);

        // CSV export
        if (exportCsv != null) {
            try (java.io.PrintWriter pw = new java.io.PrintWriter(exportCsv)) {
                pw.println("doc,kmeans,em,hier,ensemble");
                for (int i = 0; i < n; i++) {
                    pw.printf("%s,%d,%d,%d,%d%n",
                            ds.fileNames().get(i), a[i], b[i], c[i], ensemble[i]);
                }
            }
            System.out.println("Saved: " + exportCsv);
        }

        if (launchUI) SwingUtilities.invokeLater(() -> ClusterViewer.open(ds.fileNames(), ensemble));
    }

    private static void printTopTerms(SimpleKMeans kmeans, Instances tfidf, int topT) throws Exception {
        System.out.println("--- Top terms per cluster ---");
        Instances centroids = kmeans.getClusterCentroids();
        for (int ci=0; ci<centroids.numInstances(); ci++) {
            Instance center = centroids.instance(ci);
            List<int[]> list = new ArrayList<>();
            for (int j=0;j<center.numAttributes();j++) {
                if (!center.attribute(j).isNumeric()) continue;
                double w = center.value(j);
                if (w>0) list.add(new int[]{j,(int)(w*1_000_000)});
            }
            list.sort((p,q)->q[1]-p[1]);
            System.out.print("Cluster "+ci+": ");
            for (int k=0;k<Math.min(topT,list.size());k++) {
                System.out.print((k==0?"":", ")+tfidf.attribute(list.get(k)[0]).name());
            }
            System.out.println();
        }
    }

    private static double silhouette(Instances data, int[] labels) {
        int n=data.numInstances();
        Map<Integer,List<Integer>> byC=new HashMap<>();
        for (int i=0;i<n;i++) byC.computeIfAbsent(labels[i],x->new ArrayList<>()).add(i);
        double total=0;
        for (int i=0;i<n;i++){
            int ci=labels[i];
            double ai=0; int ca=0;
            for(int j:byC.get(ci)) if(j!=i){ ai+=dist(data.instance(i),data.instance(j)); ca++; }
            ai=(ca>0)?ai/ca:0;
            double bi=Double.POSITIVE_INFINITY;
            for(var e:byC.entrySet()){
                if(e.getKey()==ci) continue;
                double sum=0; int cnt=0;
                for(int j:e.getValue()){ sum+=dist(data.instance(i),data.instance(j)); cnt++; }
                if(cnt>0) bi=Math.min(bi,sum/cnt);
            }
            double si=(Double.isInfinite(bi)&&ca==0)?0: (bi>ai?(bi-ai)/bi:(ai>0?(bi-ai)/ai:0));
            total+=si;
        }
        return total/n;
    }
    private static double dist(Instance a, Instance b){
        double dot=0,na=0,nb=0;
        for(int i=0;i<a.numAttributes();i++){
            if(!a.attribute(i).isNumeric()) continue;
            double va=a.value(i),vb=b.value(i);
            dot+=va*vb; na+=va*va; nb+=vb*vb;
        }
        if(na==0||nb==0) return 1;
        return 1-dot/(Math.sqrt(na)*Math.sqrt(nb));
    }
}
