import { useEffect, useState } from "react";
import {
  Search,
  ShoppingBasket,
  X,
  Plus,
  Sparkles,
  LoaderCircle,
  Package,
  TrendingUp,
  Target,
  BarChart3,
  AlertCircle,
  RefreshCw,
} from "lucide-react";

import {
  searchProducts,
  getRecommendations,
} from "../services/recommendationService";

function formatPercent(value) {
  return `${(Number(value) * 100).toFixed(2)}%`;
}

function formatNumber(value) {
  return Number(value).toFixed(3);
}

export default function ProductRecommendation() {
  const [query, setQuery] = useState("");
  const [searchResults, setSearchResults] = useState([]);
  const [selectedProducts, setSelectedProducts] = useState([]);
  const [topN, setTopN] = useState(5);

  const [searchLoading, setSearchLoading] = useState(false);
  const [recommendationLoading, setRecommendationLoading] = useState(false);

  const [recommendationData, setRecommendationData] = useState(null);
  const [searchError, setSearchError] = useState("");
  const [recommendationError, setRecommendationError] = useState("");

  useEffect(() => {
    const keyword = query.trim();

    if (keyword.length < 2) {
      setSearchResults([]);
      setSearchError("");
      setSearchLoading(false);
      return;
    }

    let cancelled = false;

    const timer = setTimeout(async () => {
      setSearchLoading(true);
      setSearchError("");

      try {
        const result = await searchProducts(keyword, 20);

        if (!cancelled) {
          setSearchResults(result.data || []);
        }
      } catch (error) {
        if (!cancelled) {
          setSearchResults([]);
          setSearchError(
            error.response?.data?.detail ||
            "Gagal mengambil katalog produk."
          );
        }
      } finally {
        if (!cancelled) {
          setSearchLoading(false);
        }
      }
    }, 350);

    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [query]);

  const addProduct = (product) => {
    const alreadySelected = selectedProducts.some(
      (item) => item.stock_code === product.stock_code
    );

    if (alreadySelected) return;

    setSelectedProducts((previous) => [...previous, product]);
    setQuery("");
    setSearchResults([]);
    setRecommendationData(null);
    setRecommendationError("");
  };

  const removeProduct = (stockCode) => {
    setSelectedProducts((previous) =>
      previous.filter((item) => item.stock_code !== stockCode)
    );

    setRecommendationData(null);
  };

  const handleRecommendation = async () => {
    if (selectedProducts.length === 0) return;

    setRecommendationLoading(true);
    setRecommendationError("");
    setRecommendationData(null);

    try {
      const result = await getRecommendations(
        selectedProducts.map((item) => item.stock_code),
        topN
      );

      setRecommendationData(result);
    } catch (error) {
      setRecommendationError(
        error.response?.data?.detail ||
        "Terjadi kesalahan saat menghasilkan rekomendasi."
      );
    } finally {
      setRecommendationLoading(false);
    }
  };

  const clearBasket = () => {
    setSelectedProducts([]);
    setRecommendationData(null);
    setRecommendationError("");
  };

  const recommendations = recommendationData?.recommendations || [];

  return (
    <div className="space-y-6 pb-8">
      {/* Page Header */}
      <div>
        <div className="flex items-center gap-2 text-sm text-indigo-600 font-medium mb-2">
          <Sparkles size={16} />
          <span>AI-Powered Intelligence</span>
        </div>

        <h1 className="text-2xl font-bold text-slate-800">
          Product Recommendation
        </h1>

        <p className="text-sm text-slate-500 mt-1">
          Temukan produk yang berpotensi dibeli bersama berdasarkan pola
          transaksi pelanggan.
        </p>
      </div>

      {/* Model Information */}
      <div className="bg-gradient-to-r from-indigo-600 to-violet-600 rounded-2xl p-5 text-white">
        <div className="flex items-center gap-3">
          <div className="bg-white/15 p-3 rounded-xl">
            <Sparkles size={24} />
          </div>

          <div>
            <p className="text-sm text-indigo-100">
              Recommendation Engine
            </p>
            <h2 className="text-lg font-semibold">
              FP-Growth Association Rules
            </h2>
            <p className="text-xs text-indigo-100 mt-1">
              Market Basket Analysis
            </p>
          </div>
        </div>
      </div>

      {/* Product Search */}
      <section className="bg-white border border-slate-200 rounded-2xl p-5">
        <div className="flex items-center gap-2 mb-4">
          <Search size={19} className="text-indigo-600" />
          <h2 className="font-semibold text-slate-800">
            Search Products
          </h2>
        </div>

        <div className="relative">
          <div className="flex items-center border border-slate-300 rounded-xl px-4 py-3 focus-within:ring-2 focus-within:ring-indigo-100 focus-within:border-indigo-500">
            <Search size={18} className="text-slate-400 shrink-0" />

            <input
              type="text"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="Cari nama produk atau Stock Code..."
              className="w-full outline-none px-3 text-sm text-slate-700 placeholder:text-slate-400"
            />

            {searchLoading && (
              <LoaderCircle
                size={18}
                className="animate-spin text-indigo-500"
              />
            )}

            {query && !searchLoading && (
              <button
                onClick={() => setQuery("")}
                className="text-slate-400 hover:text-slate-700"
              >
                <X size={18} />
              </button>
            )}
          </div>

          {query.trim().length >= 2 && (
            <div className="mt-2 border border-slate-200 rounded-xl overflow-hidden">
              {searchLoading ? (
                <div className="p-4 text-sm text-slate-500">
                  Mencari produk...
                </div>
              ) : searchError ? (
                <div className="p-4 text-sm text-red-600">
                  {searchError}
                </div>
              ) : searchResults.length > 0 ? (
                <div className="max-h-72 overflow-y-auto divide-y divide-slate-100">
                  {searchResults.map((product) => {
                    const isSelected = selectedProducts.some(
                      (item) => item.stock_code === product.stock_code
                    );

                    return (
                      <div
                        key={product.stock_code}
                        className="flex items-center justify-between gap-3 p-3 hover:bg-slate-50"
                      >
                        <div className="min-w-0">
                          <p className="text-sm font-medium text-slate-700">
                            {product.product_name}
                          </p>
                          <p className="text-xs text-slate-400 mt-1">
                            Stock Code: {product.stock_code}
                          </p>
                        </div>

                        <button
                          disabled={isSelected}
                          onClick={() => addProduct(product)}
                          className={`shrink-0 flex items-center gap-1 px-3 py-2 rounded-lg text-xs font-medium ${
                            isSelected
                              ? "bg-slate-100 text-slate-400 cursor-not-allowed"
                              : "bg-indigo-50 text-indigo-600 hover:bg-indigo-100"
                          }`}
                        >
                          {isSelected ? (
                            "Added"
                          ) : (
                            <>
                              <Plus size={14} />
                              Add
                            </>
                          )}
                        </button>
                      </div>
                    );
                  })}
                </div>
              ) : (
                <div className="p-4 text-sm text-slate-500">
                  Produk tidak ditemukan.
                </div>
              )}
            </div>
          )}

          <p className="text-xs text-slate-400 mt-2">
            Masukkan minimal 2 karakter untuk mencari produk.
          </p>
        </div>
      </section>

      {/* Selected Products */}
      <section className="bg-white border border-slate-200 rounded-2xl p-5">
        <div className="flex items-center justify-between mb-4">
          <div className="flex items-center gap-2">
            <ShoppingBasket size={19} className="text-indigo-600" />
            <h2 className="font-semibold text-slate-800">
              Input Basket
            </h2>
            <span className="bg-indigo-50 text-indigo-600 text-xs font-semibold px-2 py-1 rounded-full">
              {selectedProducts.length} products
            </span>
          </div>

          {selectedProducts.length > 0 && (
            <button
              onClick={clearBasket}
              className="text-xs text-red-500 hover:text-red-700"
            >
              Clear all
            </button>
          )}
        </div>

        {selectedProducts.length === 0 ? (
          <div className="border border-dashed border-slate-300 rounded-xl py-10 text-center">
            <Package size={30} className="mx-auto text-slate-300 mb-2" />
            <p className="text-sm font-medium text-slate-600">
              Basket masih kosong
            </p>
            <p className="text-xs text-slate-400 mt-1">
              Cari dan tambahkan produk untuk memulai analisis.
            </p>
          </div>
        ) : (
          <div className="space-y-2">
            {selectedProducts.map((product) => (
              <div
                key={product.stock_code}
                className="flex items-center justify-between gap-3 p-3 bg-slate-50 rounded-xl"
              >
                <div className="flex items-center gap-3 min-w-0">
                  <div className="bg-indigo-100 text-indigo-600 p-2 rounded-lg">
                    <Package size={17} />
                  </div>

                  <div className="min-w-0">
                    <p className="text-sm font-medium text-slate-700 truncate">
                      {product.product_name}
                    </p>
                    <p className="text-xs text-slate-400">
                      Stock Code: {product.stock_code}
                    </p>
                  </div>
                </div>

                <button
                  onClick={() => removeProduct(product.stock_code)}
                  className="text-slate-400 hover:text-red-500 p-2"
                  aria-label="Remove product"
                >
                  <X size={17} />
                </button>
              </div>
            ))}
          </div>
        )}

        <div className="flex flex-col sm:flex-row sm:items-center gap-3 mt-5">
          <div className="flex items-center gap-3">
            <label className="text-sm text-slate-600 whitespace-nowrap">
              Number of recommendations
            </label>

            <select
              value={topN}
              onChange={(event) => setTopN(Number(event.target.value))}
              className="border border-slate-300 rounded-lg px-3 py-2 text-sm outline-none focus:ring-2 focus:ring-indigo-100"
            >
              {[5, 10, 15, 20].map((number) => (
                <option key={number} value={number}>
                  {number}
                </option>
              ))}
            </select>
          </div>

          <button
            onClick={handleRecommendation}
            disabled={
              selectedProducts.length === 0 || recommendationLoading
            }
            className="sm:ml-auto flex items-center justify-center gap-2 bg-indigo-600 hover:bg-indigo-700 disabled:bg-slate-300 disabled:cursor-not-allowed text-white px-5 py-3 rounded-xl text-sm font-semibold transition-colors"
          >
            {recommendationLoading ? (
              <>
                <LoaderCircle size={17} className="animate-spin" />
                Generating...
              </>
            ) : (
              <>
                <Sparkles size={17} />
                Generate Recommendation
              </>
            )}
          </button>
        </div>
      </section>

      {/* Recommendation Error */}
      {recommendationError && (
        <div className="flex items-start gap-3 p-4 bg-red-50 border border-red-200 rounded-xl text-red-700">
          <AlertCircle size={19} className="shrink-0 mt-0.5" />
          <div>
            <p className="text-sm font-semibold">
              Recommendation failed
            </p>
            <p className="text-sm mt-1">{recommendationError}</p>
          </div>
        </div>
      )}

      {/* Recommendation Results */}
      {recommendationData && (
        <section className="space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <div className="flex items-center gap-2">
                <Sparkles size={19} className="text-indigo-600" />
                <h2 className="font-semibold text-slate-800">
                  Recommendation Results
                </h2>
              </div>
              <p className="text-xs text-slate-500 mt-1">
                Generated using {recommendationData.model}
              </p>
            </div>

            <button
              onClick={handleRecommendation}
              disabled={recommendationLoading}
              className="flex items-center gap-2 text-xs text-indigo-600 hover:text-indigo-800 font-medium"
            >
              <RefreshCw size={14} />
              Regenerate
            </button>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div className="bg-white border border-slate-200 rounded-xl p-4">
              <div className="flex items-center gap-2 text-slate-500 text-xs">
                <Target size={15} />
                Recommendations Found
              </div>
              <p className="text-2xl font-bold text-slate-800 mt-2">
                {recommendationData.recommendation_count}
              </p>
            </div>

            <div className="bg-white border border-slate-200 rounded-xl p-4">
              <div className="flex items-center gap-2 text-slate-500 text-xs">
                <BarChart3 size={15} />
                Input Products
              </div>
              <p className="text-2xl font-bold text-slate-800 mt-2">
                {recommendationData.input_products?.length || 0}
              </p>
            </div>
          </div>

          {recommendations.length > 0 ? (
            <div className="bg-white border border-slate-200 rounded-2xl overflow-hidden">
              <div className="p-5 border-b border-slate-100">
                <h3 className="font-semibold text-slate-800">
                  Suggested Products
                </h3>
                <p className="text-xs text-slate-500 mt-1">
                  Produk yang memiliki asosiasi dengan input basket.
                </p>
              </div>

              <div className="divide-y divide-slate-100">
                {recommendations.map((item, index) => (
                  <div
                    key={`${item.stock_code}-${index}`}
                    className="p-5 hover:bg-slate-50/70 transition-colors"
                  >
                    <div className="flex items-start gap-3">
                      <div className="w-9 h-9 rounded-xl bg-indigo-50 text-indigo-600 flex items-center justify-center font-bold text-sm shrink-0">
                        {index + 1}
                      </div>

                      <div className="flex-1 min-w-0">
                        <div className="flex flex-col sm:flex-row sm:items-start sm:justify-between gap-2">
                          <div>
                            <h4 className="text-sm font-semibold text-slate-800">
                              {item.product_name}
                            </h4>
                            <p className="text-xs text-slate-400 mt-1">
                              Stock Code: {item.stock_code}
                            </p>
                          </div>

                          <span className="text-xs font-semibold text-emerald-700 bg-emerald-50 px-2.5 py-1 rounded-full w-fit">
                            {formatPercent(item.confidence)} confidence
                          </span>
                        </div>

                        <div className="grid grid-cols-3 gap-3 mt-4">
                          <div>
                            <div className="flex items-center gap-1 text-xs text-slate-400">
                              <TrendingUp size={13} />
                              Confidence
                            </div>
                            <p className="text-sm font-semibold text-slate-700 mt-1">
                              {formatPercent(item.confidence)}
                            </p>
                          </div>

                          <div>
                            <div className="text-xs text-slate-400">
                              Lift
                            </div>
                            <p className="text-sm font-semibold text-slate-700 mt-1">
                              {formatNumber(item.lift)}
                            </p>
                          </div>

                          <div>
                            <div className="text-xs text-slate-400">
                              Support
                            </div>
                            <p className="text-sm font-semibold text-slate-700 mt-1">
                              {formatPercent(item.support)}
                            </p>
                          </div>
                        </div>
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          ) : (
            <div className="bg-white border border-slate-200 rounded-2xl p-8 text-center">
              <Package size={32} className="mx-auto text-slate-300 mb-3" />
              <h3 className="font-semibold text-slate-700">
                No recommendations found
              </h3>
              <p className="text-sm text-slate-500 mt-1">
                Model tidak menemukan produk terkait untuk kombinasi input ini.
                Coba gunakan kombinasi produk lain.
              </p>
            </div>
          )}

          <p className="text-xs text-slate-400">
            Confidence menunjukkan kekuatan aturan asosiasi, lift menunjukkan
            kekuatan asosiasi dibandingkan kejadian independen, dan support
            menunjukkan proporsi transaksi yang memuat kombinasi terkait.
          </p>
        </section>
      )}
    </div>
  );
}
