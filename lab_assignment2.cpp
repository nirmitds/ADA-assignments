/*
 * ============================================================
 * ENCS256 - Analysis and Design of Algorithms Lab
 * Lab Assignment 2: Advanced Algorithm Design Paradigms
 * ============================================================
 * Tasks Covered:
 *   Task 1 - Divide and Conquer Algorithms
 *   Task 2 - Sorting Performance Comparison
 *   Task 3 - Greedy Algorithms
 *   Task 4 - Dynamic Programming
 *   Task 5 - Travelling Salesman Problem (Held-Karp DP)
 *
 * Compile: g++ -O2 -o lab2 lab_assignment2.cpp
 * Run    : ./lab2
 * ============================================================
 */

#include <iostream>
#include <vector>
#include <algorithm>
#include <chrono>
#include <climits>
#include <queue>
#include <map>
#include <string>
#include <cmath>
#include <random>
#include <iomanip>
using namespace std;

// ─────────────────────────── Utility ────────────────────────────
// Returns current time in microseconds
double getTime() {
    using namespace chrono;
    return duration_cast<microseconds>(
        high_resolution_clock::now().time_since_epoch()).count();
}

// Print a simple ASCII bar chart row
void printBar(long long microseconds) {
    int bars = microseconds / 10;            // scale: 1 bar = 10 µs
    if (bars > 50) bars = 50;               // cap at 50 characters
    cout << "[";
    for (int i = 0; i < bars; i++) cout << "=";
    for (int i = bars; i < 50; i++) cout << " ";
    cout << "] " << microseconds << " µs\n";
}

void printHeader(const string& title) {
    cout << "\n" << string(60, '=') << "\n";
    cout << "  " << title << "\n";
    cout << string(60, '=') << "\n";
}

void printSubHeader(const string& title) {
    cout << "\n--- " << title << " ---\n";
}

// ================================================================
//          TASK 1 — DIVIDE AND CONQUER ALGORITHMS
// ================================================================

// ──────────────── 1a. Binary Search ─────────────────────────────
// Searches for 'target' in sorted array arr[low..high]
// Returns index if found, -1 otherwise
int binarySearch(vector<int>& arr, int low, int high, int target) {
    if (low > high) return -1;              // base case: not found
    int mid = low + (high - low) / 2;      // avoid overflow
    if (arr[mid] == target) return mid;
    if (arr[mid] > target)
        return binarySearch(arr, low, mid - 1, target);  // search left
    return binarySearch(arr, mid + 1, high, target);     // search right
}

// ──────────────── 1b. Merge Sort ────────────────────────────────
// Merges two sorted halves: arr[low..mid] and arr[mid+1..high]
void merge(vector<int>& arr, int low, int mid, int high) {
    // Sizes of the two sub-arrays
    int n1 = mid - low + 1;
    int n2 = high - mid;

    vector<int> left(n1), right(n2);

    // Copy data into temporary arrays
    for (int i = 0; i < n1; i++) left[i]  = arr[low + i];
    for (int j = 0; j < n2; j++) right[j] = arr[mid + 1 + j];

    // Merge back into arr
    int i = 0, j = 0, k = low;
    while (i < n1 && j < n2) {
        if (left[i] <= right[j]) arr[k++] = left[i++];
        else                     arr[k++] = right[j++];
    }
    while (i < n1) arr[k++] = left[i++];
    while (j < n2) arr[k++] = right[j++];
}

void mergeSort(vector<int>& arr, int low, int high) {
    if (low >= high) return;                // base case: single element
    int mid = low + (high - low) / 2;
    mergeSort(arr, low, mid);               // sort left half
    mergeSort(arr, mid + 1, high);          // sort right half
    merge(arr, low, mid, high);             // merge sorted halves
}

// ──────────────── 1c. Quick Sort ────────────────────────────────
// Partition: place pivot in correct position, elements < pivot on
// left and elements > pivot on right
int partition(vector<int>& arr, int low, int high) {
    int pivot = arr[high];                  // choose last element as pivot
    int i = low - 1;                        // index of smaller element
    for (int j = low; j < high; j++) {
        if (arr[j] <= pivot) {
            i++;
            swap(arr[i], arr[j]);
        }
    }
    swap(arr[i + 1], arr[high]);            // place pivot in correct spot
    return i + 1;
}

void quickSort(vector<int>& arr, int low, int high) {
    if (low < high) {
        int pi = partition(arr, low, high); // pi = pivot index
        quickSort(arr, low, pi - 1);        // sort left of pivot
        quickSort(arr, pi + 1, high);       // sort right of pivot
    }
}

// ──────────────── 1d. Find Max and Min using D&C ─────────────────
pair<int,int> findMaxMin(vector<int>& arr, int low, int high) {
    // Base case: only one element
    if (low == high) return {arr[low], arr[low]};

    // Base case: two elements
    if (high == low + 1) {
        if (arr[low] > arr[high]) return {arr[low],  arr[high]};
        else                       return {arr[high], arr[low]};
    }

    int mid = low + (high - low) / 2;
    auto [maxL, minL] = findMaxMin(arr, low, mid);       // left half
    auto [maxR, minR] = findMaxMin(arr, mid + 1, high);  // right half

    return {max(maxL, maxR), min(minL, minR)};
}

// ──────────────── 1e. Strassen's Matrix Multiplication ───────────
// Add two n×n matrices
vector<vector<long long>> matAdd(const vector<vector<long long>>& A,
                                  const vector<vector<long long>>& B) {
    int n = A.size();
    vector<vector<long long>> C(n, vector<long long>(n, 0));
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            C[i][j] = A[i][j] + B[i][j];
    return C;
}

// Subtract two n×n matrices
vector<vector<long long>> matSub(const vector<vector<long long>>& A,
                                  const vector<vector<long long>>& B) {
    int n = A.size();
    vector<vector<long long>> C(n, vector<long long>(n, 0));
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            C[i][j] = A[i][j] - B[i][j];
    return C;
}

// Standard O(n^3) matrix multiplication (for comparison)
vector<vector<long long>> normalMatMul(const vector<vector<long long>>& A,
                                        const vector<vector<long long>>& B) {
    int n = A.size();
    vector<vector<long long>> C(n, vector<long long>(n, 0));
    for (int i = 0; i < n; i++)
        for (int k = 0; k < n; k++)
            for (int j = 0; j < n; j++)
                C[i][j] += A[i][k] * B[k][j];
    return C;
}

// Strassen's algorithm (works for n×n where n is a power of 2)
vector<vector<long long>> strassen(const vector<vector<long long>>& A,
                                    const vector<vector<long long>>& B) {
    int n = A.size();
    // Base case: 1×1 matrix
    if (n == 1) {
        return {{A[0][0] * B[0][0]}};
    }

    int half = n / 2;

    // Split A and B into four n/2 × n/2 sub-matrices each
    vector<vector<long long>> A11(half, vector<long long>(half)),
                               A12(half, vector<long long>(half)),
                               A21(half, vector<long long>(half)),
                               A22(half, vector<long long>(half)),
                               B11(half, vector<long long>(half)),
                               B12(half, vector<long long>(half)),
                               B21(half, vector<long long>(half)),
                               B22(half, vector<long long>(half));

    for (int i = 0; i < half; i++) {
        for (int j = 0; j < half; j++) {
            A11[i][j] = A[i][j];
            A12[i][j] = A[i][j + half];
            A21[i][j] = A[i + half][j];
            A22[i][j] = A[i + half][j + half];
            B11[i][j] = B[i][j];
            B12[i][j] = B[i][j + half];
            B21[i][j] = B[i + half][j];
            B22[i][j] = B[i + half][j + half];
        }
    }

    // Strassen's 7 recursive products
    auto M1 = strassen(matAdd(A11, A22), matAdd(B11, B22));
    auto M2 = strassen(matAdd(A21, A22), B11);
    auto M3 = strassen(A11, matSub(B12, B22));
    auto M4 = strassen(A22, matSub(B21, B11));
    auto M5 = strassen(matAdd(A11, A12), B22);
    auto M6 = strassen(matSub(A21, A11), matAdd(B11, B12));
    auto M7 = strassen(matSub(A12, A22), matAdd(B21, B22));

    // Combine to form result matrix C
    vector<vector<long long>> C(n, vector<long long>(n, 0));
    for (int i = 0; i < half; i++) {
        for (int j = 0; j < half; j++) {
            C[i][j]             = M1[i][j] + M4[i][j] - M5[i][j] + M7[i][j];
            C[i][j + half]      = M3[i][j] + M5[i][j];
            C[i + half][j]      = M2[i][j] + M4[i][j];
            C[i + half][j+half] = M1[i][j] - M2[i][j] + M3[i][j] + M6[i][j];
        }
    }
    return C;
}

// ──────────────── Demo for Task 1 ────────────────────────────────
void runTask1() {
    printHeader("TASK 1: DIVIDE AND CONQUER ALGORITHMS");

    // --- Binary Search ---
    printSubHeader("1a. Binary Search");
    vector<int> sortedArr = {2, 5, 8, 12, 16, 23, 38, 56, 72, 91};
    cout << "Array: ";
    for (int x : sortedArr) cout << x << " ";
    cout << "\n";
    int target = 23;
    int idx = binarySearch(sortedArr, 0, sortedArr.size() - 1, target);
    cout << "Searching for " << target << ": found at index " << idx << "\n";
    target = 99;
    idx = binarySearch(sortedArr, 0, sortedArr.size() - 1, target);
    cout << "Searching for " << target << ": " << (idx == -1 ? "not found" : "found") << "\n";

    // --- Merge Sort ---
    printSubHeader("1b. Merge Sort");
    vector<int> arr1 = {38, 27, 43, 3, 9, 82, 10};
    cout << "Before: "; for (int x : arr1) cout << x << " "; cout << "\n";
    mergeSort(arr1, 0, arr1.size() - 1);
    cout << "After : "; for (int x : arr1) cout << x << " "; cout << "\n";

    // --- Quick Sort ---
    printSubHeader("1c. Quick Sort");
    vector<int> arr2 = {64, 34, 25, 12, 22, 11, 90};
    cout << "Before: "; for (int x : arr2) cout << x << " "; cout << "\n";
    quickSort(arr2, 0, arr2.size() - 1);
    cout << "After : "; for (int x : arr2) cout << x << " "; cout << "\n";

    // --- Max/Min D&C ---
    printSubHeader("1d. Max and Min using Divide and Conquer");
    vector<int> arr3 = {3, 5, 1, 8, 4, 9, 2, 7};
    cout << "Array: "; for (int x : arr3) cout << x << " "; cout << "\n";
    auto [mx, mn] = findMaxMin(arr3, 0, arr3.size() - 1);
    cout << "Max = " << mx << ", Min = " << mn << "\n";

    // --- Strassen vs Normal ---
    printSubHeader("1e. Strassen vs Normal Matrix Multiplication (4x4)");
    // Using 4×4 for demonstration (must be power of 2)
    vector<vector<long long>> A = {{1,2,3,4},{5,6,7,8},{9,8,7,6},{5,4,3,2}};
    vector<vector<long long>> B = {{2,3,4,1},{6,7,8,5},{8,9,6,7},{4,5,2,3}};

    double t1 = getTime();
    auto resNormal = normalMatMul(A, B);
    double t2 = getTime();
    auto resStrassen = strassen(A, B);
    double t3 = getTime();

    cout << "Normal Multiplication result (first row): ";
    for (auto v : resNormal[0]) cout << v << " "; cout << "\n";
    cout << "Strassen result       (first row): ";
    for (auto v : resStrassen[0]) cout << v << " "; cout << "\n";
    cout << "Normal time   : " << (t2 - t1) << " µs\n";
    cout << "Strassen time : " << (t3 - t2) << " µs\n";
    cout << "(Note: Strassen overhead shows for small matrices; benefit is for large n)\n";
}

// ================================================================
//          TASK 2 — SORTING PERFORMANCE COMPARISON
// ================================================================

// Generate arrays for best/average/worst case
vector<int> genSorted(int n)  { // best case for merge sort, worst for quick sort
    vector<int> arr(n);
    for (int i = 0; i < n; i++) arr[i] = i;
    return arr;
}
vector<int> genReverse(int n) { // another common case
    vector<int> arr(n);
    for (int i = 0; i < n; i++) arr[i] = n - i;
    return arr;
}
vector<int> genRandom(int n) {  // average case
    vector<int> arr(n);
    mt19937 rng(42);
    for (int i = 0; i < n; i++) arr[i] = rng() % (n * 10);
    return arr;
}

// Measure time in µs for mergeSort
long long timeMerge(vector<int> arr) {
    double t1 = getTime();
    mergeSort(arr, 0, arr.size() - 1);
    double t2 = getTime();
    return (long long)(t2 - t1);
}

// Measure time in µs for quickSort
long long timeQuick(vector<int> arr) {
    double t1 = getTime();
    quickSort(arr, 0, arr.size() - 1);
    double t2 = getTime();
    return (long long)(t2 - t1);
}

void runTask2() {
    printHeader("TASK 2: SORTING PERFORMANCE COMPARISON");

    vector<int> sizes = {500, 1000, 2000, 5000, 10000};

    cout << left << setw(8)  << "Size"
         << setw(14) << "MS-Random"
         << setw(14) << "QS-Random"
         << setw(14) << "MS-Sorted"
         << setw(14) << "QS-Sorted"
         << setw(14) << "MS-Reverse"
         << "QS-Reverse\n";
    cout << string(90, '-') << "\n";

    for (int n : sizes) {
        long long msRand = timeMerge(genRandom(n));
        long long qsRand = timeQuick(genRandom(n));
        long long msSrt  = timeMerge(genSorted(n));
        long long qsSrt  = timeQuick(genSorted(n));   // worst case for basic quick sort
        long long msRev  = timeMerge(genReverse(n));
        long long qsRev  = timeQuick(genReverse(n));

        cout << left << setw(8)  << n
             << setw(14) << msRand
             << setw(14) << qsRand
             << setw(14) << msSrt
             << setw(14) << qsSrt
             << setw(14) << msRev
             << qsRev << " µs\n";
    }

    cout << "\nObservations:\n";
    cout << " - Merge Sort: O(n log n) in all cases -> consistent timing.\n";
    cout << " - Quick Sort: O(n log n) avg, O(n^2) worst (sorted input).\n";
    cout << " - For sorted arrays Quick Sort is significantly slower.\n";
    cout << " - For random arrays both are comparable; Quick Sort often faster\n"
         << "   due to lower constant factors and cache efficiency.\n";

    // ASCII Plot for Random Case
    cout << "\n[ASCII Plot] Merge Sort vs Quick Sort on Random Array (µs)\n";
    cout << string(60, '-') << "\n";
    for (int n : sizes) {
        long long ms = timeMerge(genRandom(n));
        long long qs = timeQuick(genRandom(n));
        cout << "n=" << setw(6) << n << " MergeSort: ";
        printBar(ms);
        cout << "         QuickSort: ";
        printBar(qs);
        cout << "\n";
    }
}

// ================================================================
//          TASK 3 — GREEDY ALGORITHMS
// ================================================================

// ──────────────── 3a. Fractional Knapsack ───────────────────────
struct Item {
    string name;
    double weight, value;
};

double fractionalKnapsack(vector<Item> items, double capacity) {
    // Sort by value/weight ratio in descending order (greedy choice)
    sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
        return (a.value / a.weight) > (b.value / b.weight);
    });

    double totalValue = 0.0;
    cout << "\nItems picked (Greedy Fractional Knapsack):\n";
    cout << left << setw(12) << "Item" << setw(10) << "Weight"
         << setw(10) << "Value" << setw(12) << "Taken" << "Contribution\n";
    cout << string(55, '-') << "\n";

    for (auto& item : items) {
        if (capacity <= 0) break;
        double take = min(item.weight, capacity);      // take as much as we can
        double gain = take * (item.value / item.weight);
        totalValue += gain;
        capacity   -= take;
        cout << left << setw(12) << item.name
             << setw(10) << item.weight
             << setw(10) << item.value
             << setw(12) << take
             << gain << "\n";
    }
    return totalValue;
}

// Brute-force for small input (try all 2^n subsets)
double bruteForceKnapsack(vector<Item>& items, double capacity) {
    int n = items.size();
    double best = 0;
    for (int mask = 0; mask < (1 << n); mask++) {
        double w = 0, v = 0;
        for (int i = 0; i < n; i++) {
            if (mask & (1 << i)) { w += items[i].weight; v += items[i].value; }
        }
        if (w <= capacity) best = max(best, v);
    }
    return best;
}

// ──────────────── 3b. Activity Selection ────────────────────────
struct Activity {
    string name;
    int start, finish;
};

vector<Activity> activitySelection(vector<Activity> acts) {
    // Sort by finish time (greedy choice: earliest finish first)
    sort(acts.begin(), acts.end(), [](const Activity& a, const Activity& b) {
        return a.finish < b.finish;
    });

    vector<Activity> selected;
    int lastFinish = -1;

    for (auto& act : acts) {
        if (act.start >= lastFinish) {          // non-overlapping
            selected.push_back(act);
            lastFinish = act.finish;
        }
    }
    return selected;
}

// ──────────────── 3c. Huffman Coding ────────────────────────────
struct HuffNode {
    char ch;
    int  freq;
    HuffNode* left;
    HuffNode* right;
    HuffNode(char c, int f) : ch(c), freq(f), left(nullptr), right(nullptr) {}
};

// Custom comparator for min-heap (priority queue)
struct Compare {
    bool operator()(HuffNode* a, HuffNode* b) { return a->freq > b->freq; }
};

// Recursively generate codes by traversing the tree
void generateCodes(HuffNode* root, const string& code, map<char, string>& codes) {
    if (!root) return;
    if (!root->left && !root->right) {          // leaf node
        codes[root->ch] = code;
        return;
    }
    generateCodes(root->left,  code + "0", codes);
    generateCodes(root->right, code + "1", codes);
}

void huffmanCoding(const string& text) {
    // Count frequency of each character
    map<char, int> freq;
    for (char c : text) freq[c]++;

    // Build min-heap with one node per character
    priority_queue<HuffNode*, vector<HuffNode*>, Compare> pq;
    for (auto& [ch, f] : freq) pq.push(new HuffNode(ch, f));

    // Build Huffman tree by merging the two smallest nodes
    while (pq.size() > 1) {
        HuffNode* left  = pq.top(); pq.pop();
        HuffNode* right = pq.top(); pq.pop();
        HuffNode* parent = new HuffNode('\0', left->freq + right->freq);
        parent->left  = left;
        parent->right = right;
        pq.push(parent);
    }

    HuffNode* root = pq.top();
    map<char, string> codes;
    generateCodes(root, "", codes);

    // Print codes and calculate compression
    int originalBits = text.size() * 8;
    int compressedBits = 0;
    cout << "\nHuffman Codes:\n";
    cout << left << setw(8) << "Char" << setw(8) << "Freq" << "Code\n";
    cout << string(30, '-') << "\n";
    for (auto& [ch, f] : freq) {
        cout << setw(8) << ch << setw(8) << f << codes[ch] << "\n";
        compressedBits += f * codes[ch].size();
    }

    // Encode the full text
    string encoded = "";
    for (char c : text) encoded += codes[c];

    cout << "\nOriginal text    : " << text << "\n";
    cout << "Encoded bits     : " << encoded.substr(0, 40) << "...\n";
    cout << "Original bits    : " << originalBits << "\n";
    cout << "Compressed bits  : " << compressedBits << "\n";
    cout << "Compression ratio: "
         << fixed << setprecision(2)
         << (double)compressedBits / originalBits * 100 << "%\n";
}

void runTask3() {
    printHeader("TASK 3: GREEDY ALGORITHMS");

    // --- Fractional Knapsack ---
    printSubHeader("3a. Fractional Knapsack");
    vector<Item> items = {
        {"Gold",    10, 60},
        {"Silver",  20, 100},
        {"Bronze",  30, 120},
        {"Diamond",  5, 80},
        {"Emerald", 15, 90}
    };
    double capacity = 50;
    cout << "Knapsack capacity: " << capacity << "\n";
    double greedy = fractionalKnapsack(items, capacity);
    cout << "\nGreedy total value : " << greedy << "\n";

    // Brute-force comparison (whole items only)
    double brute = bruteForceKnapsack(items, capacity);
    cout << "Brute-force (0/1)  : " << brute
         << "  (greedy >= brute for fractional)\n";

    // --- Activity Selection ---
    printSubHeader("3b. Activity Selection Problem");
    vector<Activity> activities = {
        {"A1", 1, 4}, {"A2", 3, 5}, {"A3", 0, 6},
        {"A4", 5, 7}, {"A5", 3, 9}, {"A6", 5, 9},
        {"A7", 6, 10}, {"A8", 8, 11}, {"A9", 8, 12}, {"A10", 2, 14}
    };
    cout << "All activities (start, finish):\n";
    for (auto& a : activities)
        cout << "  " << a.name << ": [" << a.start << ", " << a.finish << "]\n";

    auto selected = activitySelection(activities);
    cout << "\nSelected activities (" << selected.size() << "):\n";
    for (auto& a : selected)
        cout << "  " << a.name << ": [" << a.start << ", " << a.finish << "]\n";

    // --- Huffman Coding ---
    printSubHeader("3c. Huffman Coding");
    string text = "this is an example of a huffman tree";
    huffmanCoding(text);
}

// ================================================================
//          TASK 4 — DYNAMIC PROGRAMMING
// ================================================================

// ──────────────── 4a. Longest Common Subsequence ─────────────────
int lcs(const string& X, const string& Y) {
    int m = X.size(), n = Y.size();
    // dp[i][j] = LCS length of X[0..i-1] and Y[0..j-1]
    vector<vector<int>> dp(m + 1, vector<int>(n + 1, 0));

    for (int i = 1; i <= m; i++) {
        for (int j = 1; j <= n; j++) {
            if (X[i-1] == Y[j-1])
                dp[i][j] = dp[i-1][j-1] + 1;   // characters match
            else
                dp[i][j] = max(dp[i-1][j], dp[i][j-1]); // take the better option
        }
    }

    // Print partial DP table
    cout << "\nDP Table (partial - up to 6x6):\n";
    cout << "    ";
    for (int j = 0; j < min(n, 6); j++) cout << setw(4) << Y[j];
    cout << "\n";
    for (int i = 1; i <= min(m, 6); i++) {
        cout << setw(4) << X[i-1];
        for (int j = 1; j <= min(n, 6); j++) cout << setw(4) << dp[i][j];
        cout << "\n";
    }

    // Traceback to find the actual LCS string
    string lcsStr = "";
    int i = m, j = n;
    while (i > 0 && j > 0) {
        if (X[i-1] == Y[j-1]) { lcsStr = X[i-1] + lcsStr; i--; j--; }
        else if (dp[i-1][j] > dp[i][j-1]) i--;
        else j--;
    }
    cout << "LCS string : \"" << lcsStr << "\"\n";
    return dp[m][n];
}

// ──────────────── 4b. 0/1 Knapsack (DP) ─────────────────────────
int knapsack01(vector<int>& weights, vector<int>& values, int capacity) {
    int n = weights.size();
    // dp[i][w] = max value using first i items with capacity w
    vector<vector<int>> dp(n + 1, vector<int>(capacity + 1, 0));

    for (int i = 1; i <= n; i++) {
        for (int w = 0; w <= capacity; w++) {
            // Don't take item i
            dp[i][w] = dp[i-1][w];
            // Take item i (if it fits)
            if (weights[i-1] <= w)
                dp[i][w] = max(dp[i][w], dp[i-1][w - weights[i-1]] + values[i-1]);
        }
    }

    // Traceback: find which items are included
    cout << "\nItems selected (0/1 Knapsack):\n";
    int w = capacity;
    for (int i = n; i > 0; i--) {
        if (dp[i][w] != dp[i-1][w]) {
            cout << "  Item " << i << " (weight=" << weights[i-1]
                 << ", value=" << values[i-1] << ")\n";
            w -= weights[i-1];
        }
    }

    // Print partial DP table
    cout << "\nDP Table (items vs capacity, partial up to 6 cols):\n";
    cout << "i\\w";
    for (int c = 0; c <= min(capacity, 6); c++) cout << setw(4) << c;
    cout << "\n";
    for (int i = 0; i <= n; i++) {
        cout << setw(3) << i;
        for (int c = 0; c <= min(capacity, 6); c++) cout << setw(4) << dp[i][c];
        cout << "\n";
    }

    return dp[n][capacity];
}

// ──────────────── 4c. Matrix Chain Multiplication ─────────────────
// p[] = dimensions: matrix i has dimensions p[i-1] × p[i]
// Returns minimum number of scalar multiplications
int matrixChain(vector<int>& p) {
    int n = p.size() - 1;  // number of matrices
    // dp[i][j] = min cost to multiply matrices i..j
    vector<vector<int>> dp(n + 1, vector<int>(n + 1, 0));
    // bracket[i][j] = optimal split point
    vector<vector<int>> bracket(n + 1, vector<int>(n + 1, 0));

    // l = chain length
    for (int l = 2; l <= n; l++) {
        for (int i = 1; i <= n - l + 1; i++) {
            int j = i + l - 1;
            dp[i][j] = INT_MAX;
            for (int k = i; k < j; k++) {
                // Cost = cost(i..k) + cost(k+1..j) + cost of combining
                int cost = dp[i][k] + dp[k+1][j] + p[i-1] * p[k] * p[j];
                if (cost < dp[i][j]) {
                    dp[i][j]      = cost;
                    bracket[i][j] = k;
                }
            }
        }
    }

    // Print DP table
    cout << "\nDP Table (min cost):\n";
    cout << "   ";
    for (int j = 1; j <= n; j++) cout << setw(8) << j;
    cout << "\n";
    for (int i = 1; i <= n; i++) {
        cout << setw(3) << i;
        for (int j = 1; j <= n; j++) {
            if (j < i) cout << setw(8) << "-";
            else        cout << setw(8) << dp[i][j];
        }
        cout << "\n";
    }

    return dp[1][n];
}

void runTask4() {
    printHeader("TASK 4: DYNAMIC PROGRAMMING");

    // --- LCS ---
    printSubHeader("4a. Longest Common Subsequence");
    string X = "ABCBDAB", Y = "BDCAB";
    cout << "X = \"" << X << "\"\n";
    cout << "Y = \"" << Y << "\"\n";
    int lcsLen = lcs(X, Y);
    cout << "LCS length : " << lcsLen << "\n";

    // --- 0/1 Knapsack ---
    printSubHeader("4b. 0/1 Knapsack (DP)");
    vector<int> weights = {2, 3, 4, 5};
    vector<int> values  = {3, 4, 5, 6};
    int capacity = 8;
    cout << "Capacity = " << capacity << "\n";
    cout << "Items: weight/value = ";
    for (int i = 0; i < (int)weights.size(); i++)
        cout << weights[i] << "/" << values[i] << "  ";
    cout << "\n";
    int maxVal = knapsack01(weights, values, capacity);
    cout << "Maximum value = " << maxVal << "\n";

    // --- Matrix Chain ---
    printSubHeader("4c. Matrix Chain Multiplication");
    // 4 matrices: 30×35, 35×15, 15×5, 5×10
    vector<int> p = {30, 35, 15, 5, 10};
    cout << "Matrix dimensions: ";
    for (int i = 0; i < (int)p.size() - 1; i++)
        cout << p[i] << "x" << p[i+1] << "  ";
    cout << "\n";
    int minOps = matrixChain(p);
    cout << "Min multiplications = " << minOps << "\n";

    // --- Timing for increasing sizes ---
    printSubHeader("Execution Time: LCS with Increasing String Length");
    cout << left << setw(12) << "Length" << "Time (µs)\n";
    cout << string(25, '-') << "\n";
    for (int len : {50, 100, 200, 400, 800}) {
        string a(len, 'A'), b(len, 'B');
        // Make them partially same for non-trivial LCS
        for (int i = 0; i < len; i += 3) a[i] = b[i] = 'C';
        vector<vector<int>> dp(len + 1, vector<int>(len + 1, 0));
        double t1 = getTime();
        for (int i = 1; i <= len; i++)
            for (int j = 1; j <= len; j++) {
                if (a[i-1] == b[j-1]) dp[i][j] = dp[i-1][j-1] + 1;
                else dp[i][j] = max(dp[i-1][j], dp[i][j-1]);
            }
        double t2 = getTime();
        cout << setw(12) << len << (long long)(t2 - t1) << " µs\n";
    }
}

// ================================================================
//          TASK 5 — TRAVELLING SALESMAN PROBLEM (Held-Karp)
// ================================================================

const int INF = INT_MAX / 2;

// dist[i][j] = distance between city i and city j
// dp[S][i]   = min cost to visit all cities in set S, ending at city i
// S is represented as a bitmask

int tsp(vector<vector<int>>& dist) {
    int n = dist.size();
    int FULL = (1 << n) - 1;    // bitmask with all n bits set

    // dp[mask][i] = min cost to start at 0, visit all cities in mask, end at i
    vector<vector<int>> dp(1 << n, vector<int>(n, INF));
    // parent[mask][i] = previous city in optimal path
    vector<vector<int>> parent(1 << n, vector<int>(n, -1));

    dp[1][0] = 0;    // start at city 0, only city 0 visited

    for (int mask = 1; mask <= FULL; mask++) {
        for (int u = 0; u < n; u++) {
            if (!(mask & (1 << u))) continue;   // u not in mask
            if (dp[mask][u] == INF) continue;

            // Try extending path to city v
            for (int v = 0; v < n; v++) {
                if (mask & (1 << v)) continue;  // v already visited
                int newMask = mask | (1 << v);
                int newCost = dp[mask][u] + dist[u][v];
                if (newCost < dp[newMask][v]) {
                    dp[newMask][v] = newCost;
                    parent[newMask][v] = u;
                }
            }
        }
    }

    // Find minimum cost to return to city 0 from any final city
    int minCost = INF, lastCity = -1;
    for (int u = 1; u < n; u++) {
        if (dist[u][0] != INF && dp[FULL][u] != INF) {
            int cost = dp[FULL][u] + dist[u][0];
            if (cost < minCost) {
                minCost  = cost;
                lastCity = u;
            }
        }
    }

    // Reconstruct path
    cout << "\nOptimal Path (Held-Karp): 0";
    vector<int> path;
    int mask = FULL, cur = lastCity;
    while (cur != -1) {
        path.push_back(cur);
        int prev = parent[mask][cur];
        mask ^= (1 << cur);
        cur = prev;
    }
    reverse(path.begin(), path.end());
    for (int city : path) cout << " -> " << city;
    cout << " -> 0\n";

    return minCost;
}

void runTask5() {
    printHeader("TASK 5: TRAVELLING SALESMAN PROBLEM (Held-Karp DP)");

    // 5-city example
    printSubHeader("5-City TSP Example");
    int n = 5;
    vector<vector<int>> dist5 = {
        { 0, 10, 15, 20, 25},
        {10,  0, 35, 25, 30},
        {15, 35,  0, 30,  5},
        {20, 25, 30,  0, 15},
        {25, 30,  5, 15,  0}
    };

    cout << "Distance Matrix:\n    ";
    for (int i = 0; i < n; i++) cout << setw(5) << i;
    cout << "\n";
    for (int i = 0; i < n; i++) {
        cout << setw(4) << i;
        for (int j = 0; j < n; j++) cout << setw(5) << dist5[i][j];
        cout << "\n";
    }

    int ans = tsp(dist5);
    cout << "Minimum tour cost = " << ans << "\n";

    // Timing for increasing city counts
    printSubHeader("TSP Execution Time vs Number of Cities");
    cout << left << setw(10) << "Cities" << "Time (µs)\n";
    cout << string(25, '-') << "\n";

    mt19937 rng(42);
    for (int cities : {4, 5, 6, 7, 8, 9, 10}) {
        // Generate random symmetric distance matrix
        vector<vector<int>> d(cities, vector<int>(cities, 0));
        for (int i = 0; i < cities; i++)
            for (int j = i + 1; j < cities; j++) {
                int v = rng() % 90 + 10;
                d[i][j] = d[j][i] = v;
            }
        double t1 = getTime();
        tsp(d);
        double t2 = getTime();
        cout << setw(10) << cities << (long long)(t2 - t1) << " µs\n";
    }

    cout << "\nObservation:\n";
    cout << " - Held-Karp DP is O(n^2 * 2^n).\n";
    cout << " - Execution time roughly doubles for every extra city.\n";
    cout << " - This exponential growth makes TSP intractable for n > ~20.\n";
}

// ================================================================
//                        MAIN
// ================================================================

int main() {
    cout << "╔══════════════════════════════════════════════════════════╗\n";
    cout << "║   ENCS256 Lab Assignment 2 — Algorithm Design Paradigms  ║\n";
    cout << "╚══════════════════════════════════════════════════════════╝\n";

    runTask1();  // Divide and Conquer
    runTask2();  // Sorting Performance
    runTask3();  // Greedy Algorithms
    runTask4();  // Dynamic Programming
    runTask5();  // TSP Held-Karp

    cout << "\n" << string(60, '=') << "\n";
    cout << "  All tasks completed successfully!\n";
    cout << string(60, '=') << "\n";

    return 0;
}
