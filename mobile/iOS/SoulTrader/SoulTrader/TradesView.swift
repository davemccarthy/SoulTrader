import SwiftUI

struct TradesView: View {
    @ObservedObject var viewModel: AuthViewModel
    @State private var path = NavigationPath()

    var body: some View {
        NavigationStack(path: $path) {
            VStack(spacing: 8) {
                if let fund = viewModel.selectedFund {
                    FundSummaryCard(
                        fund: fund,
                        totalPercentTitle: viewModel.totalPercentTitle,
                        totalPercentValue: viewModel.totalPercentValue(for: fund.dashboard),
                        onTap: {
                            viewModel.toggleReturnPercentMode()
                        }
                    )
                        .padding(.horizontal, 6)
                        .padding(.top, 6)
                }

                List {
                    WealthChartCard(points: viewModel.selectedFundHistory)
                        .listRowInsets(EdgeInsets(top: 0, leading: 6, bottom: 8, trailing: 6))
                        .listRowBackground(Color.clear)
                        .listRowSeparator(.hidden)

                    if let fund = viewModel.selectedFund {
                        FundSecondarySummaryCard(
                            countTitle: "TRADES",
                            countValue: String(viewModel.trades.count),
                            equityPercent: equityPercent(
                                totalValue: fund.dashboard.totalValue,
                                portfolioValue: fund.dashboard.holdingsMarketValue
                            ),
                            middleTitle: "HOLD",
                            middleValue: formatPercent(fund.dashboard.holdingsPnl),
                            middleColor: Theme.signedColor(for: fund.dashboard.holdingsPnl),
                            trailingTitle: "TRADE",
                            trailingValue: formatPercent(fund.dashboard.tradePnl),
                            trailingColor: Theme.signedColor(for: fund.dashboard.tradePnl)
                        )
                        .listRowInsets(EdgeInsets(top: 0, leading: 6, bottom: 8, trailing: 6))
                        .listRowBackground(Color.clear)
                        .listRowSeparator(.hidden)
                    }

                    if viewModel.trades.isEmpty {
                        VStack(spacing: 8) {
                            Text("No trades to show.")
                                .appStyle(.emptyStateTitle)
                            Text("Select a fund to view its trade history.")
                                .appStyle(.emptyStateMessage)
                        }
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 24)
                        .listRowInsets(EdgeInsets(top: 8, leading: 12, bottom: 8, trailing: 12))
                        .listRowBackground(Color.clear)
                        .listRowSeparator(.hidden)
                    } else {
                        ForEach(viewModel.trades) { trade in
                            Button {
                                path.append(trade.id)
                            } label: {
                                HStack(spacing: 12) {
                                    imageTickerPair(symbol: trade.stock.symbol)
                                    middleCompanySharesPair(trade: trade)
                                    Spacer()
                                    rightAmountActionPair(trade: trade)
                                }
                                .padding(.vertical, 4)
                                .padding(.horizontal, 6)
                                .background(Theme.rowBackground, in: RoundedRectangle(cornerRadius: Theme.cardCornerRadius))
                            }
                            .buttonStyle(.plain)
                            .listRowInsets(EdgeInsets(top: 2, leading: 6, bottom: 4, trailing: 6))
                            .listRowBackground(Color.clear)
                        }
                    }
                }
                .scrollContentBackground(.hidden)
                .scrollIndicators(.hidden)
                .contentMargins(.horizontal, 0, for: .scrollContent)
                .contentMargins(.top, 0, for: .scrollContent)
                .background(Theme.appBackground)
            }
            .background(Theme.appBackground)
            .toolbar(.hidden, for: .navigationBar)
            .navigationDestination(for: Int.self) { tradeId in
                if let trade = viewModel.trades.first(where: { $0.id == tradeId }) {
                    TradeDetailView(trade: trade, viewModel: viewModel)
                } else {
                    Text("This trade is no longer available.")
                        .foregroundStyle(Theme.secondaryText)
                        .padding()
                }
            }
        }
    }

    private func imageTickerPair(symbol: String) -> some View {
        VStack(spacing: 4) {
            AsyncImage(url: URL(string: "https://images.financialmodelingprep.com/symbol/\(symbol).png")) { image in
                image.resizable().scaledToFit()
            } placeholder: {
                RoundedRectangle(cornerRadius: 5).fill(Color.gray.opacity(0.15))
            }
            .frame(width: 26, height: 26)

            Text(symbol)
                .appStyle(.tickerSymbol)
                .lineLimit(1)
        }
        .frame(width: 50, alignment: .leading)
    }

    private func middleCompanySharesPair(trade: TradeResponse) -> some View {
        let datePrefix = tradeDatePrefix(from: trade.created)
        let priceDecimal = decimal(from: trade.price) ?? 0
        let isBuy = trade.action.uppercased() == "BUY"
        // Buys: notional (fill price is on the far right). Sells: keep shares @ price.
        let subtitleDetail: String = {
            if isBuy {
                return formatCurrency(Decimal(trade.shares) * priceDecimal)
            }
            return "\(trade.shares) @ \(formatCurrency(priceDecimal))"
        }()
        return VStack(alignment: .leading, spacing: 3) {
            Text(trade.stock.company ?? trade.stock.symbol)
                .appStyle(.listHeadline)
                .lineLimit(1)
                .truncationMode(.tail)

            Text("\(datePrefix) - \(subtitleDetail)")
                .appStyle(.inlineMetricValue)
                .lineLimit(1)
                .truncationMode(.tail)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func rightAmountActionPair(trade: TradeResponse) -> some View {
        let priceDecimal = decimal(from: trade.price) ?? 0
        let isBuy = trade.action.uppercased() == "BUY"
        let sellPct = sellPnlPercent(for: trade)
        let topColor: Color = {
            guard !isBuy else { return Theme.valuePrimary }
            if let sellPct { return Theme.signedColor(for: sellPct) }
            guard let cost = decimal(from: trade.cost), cost != 0 else { return Theme.valuePrimary }
            return Theme.signedColor(for: priceDecimal - cost)
        }()
        // Buys: fill price (notional is ~uniform). Sells: P&L% when known, else proceeds.
        let topValue: String = {
            if isBuy { return formatCurrency(priceDecimal) }
            if let sellPct { return formatSignedPercent(sellPct) }
            return formatCurrency(Decimal(trade.shares) * priceDecimal)
        }()

        return VStack(alignment: .trailing, spacing: Theme.metricSpacing) {
            Text(topValue)
                .appStyle(.metricValue, color: topColor)
                .lineLimit(1)

            Text(trade.actionDisplayLabel)
                .appStyle(.inlineMetricValue, color: trade.actionDisplayColor)
                .lineLimit(1)
        }
        .frame(minWidth: 78, alignment: .trailing)
    }

    /// Realized P&L % for SELL rows (sell price vs avg cost). Nil when not a sell or cost missing.
    private func sellPnlPercent(for trade: TradeResponse) -> Double? {
        guard trade.action.uppercased() == "SELL" else { return nil }
        guard let sellPrice = decimal(from: trade.price),
              let avgCost = decimal(from: trade.cost),
              avgCost != 0 else { return nil }
        let pct = ((sellPrice / avgCost) - 1) * 100
        return NSDecimalNumber(decimal: pct).doubleValue
    }

    private func formatSignedPercent(_ value: Double) -> String {
        String(format: "%@%.2f%%", value >= 0 ? "+" : "", value)
    }

    private func decimal(from text: String?) -> Decimal? {
        guard let text, !text.isEmpty else { return nil }
        return Decimal(string: text)
    }

    private func formatCurrency(_ value: Decimal?) -> String {
        Theme.formatCurrency(value)
    }

    private func formatPercent(_ value: Double?) -> String {
        guard let value else { return "0.00%" }
        return String(format: "%.2f%%", value)
    }

    private func equityPercent(totalValue: Double, portfolioValue: Double) -> Double? {
        guard totalValue > 0 else { return nil }
        return (portfolioValue / totalValue) * 100
    }

    private func tradeDatePrefix(from isoString: String?) -> String {
        guard let isoString else { return "Date" }
        let formatter = ISO8601DateFormatter()
        formatter.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        let parsedWithFractions = formatter.date(from: isoString)
        if parsedWithFractions == nil {
            formatter.formatOptions = [.withInternetDateTime]
        }
        guard let date = parsedWithFractions ?? formatter.date(from: isoString) else { return "Date" }

        let calendar = Calendar.current
        if calendar.isDateInToday(date) {
            return "Today"
        }
        if calendar.isDateInYesterday(date) {
            let weekdayFormatter = DateFormatter()
            weekdayFormatter.dateFormat = "EEEE"
            return weekdayFormatter.string(from: date)
        }

        let now = Date()
        if let days = calendar.dateComponents([.day], from: calendar.startOfDay(for: date), to: calendar.startOfDay(for: now)).day,
           days >= 0, days <= 5 {
            let weekdayFormatter = DateFormatter()
            weekdayFormatter.dateFormat = "EEEE"
            return weekdayFormatter.string(from: date)
        }

        let shortFormatter = DateFormatter()
        shortFormatter.dateFormat = "MMM d"
        return shortFormatter.string(from: date)
    }
}

// MARK: - Trade detail (step 1: header mirrors holding detail)

struct TradeDetailView: View {
    let trade: TradeResponse
    @ObservedObject var viewModel: AuthViewModel
    @Environment(\.dismiss) private var dismiss
    @State private var sharePricePoints: [StockPriceChartPoint] = []

    private var tradeExecutionChartDate: Date? {
        guard let isoString = trade.created, !isoString.isEmpty else { return nil }
        let withFraction = ISO8601DateFormatter()
        withFraction.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        let plain = ISO8601DateFormatter()
        plain.formatOptions = [.withInternetDateTime]
        return withFraction.date(from: isoString) ?? plain.date(from: isoString)
    }

    private var tradeExecutionPriceDouble: Double? {
        let s = trade.price
        guard !s.isEmpty, let d = Decimal(string: s) else { return nil }
        return NSDecimalNumber(decimal: d).doubleValue
    }

    var body: some View {
        ScrollView {
            VStack(spacing: 10) {
                headerCard
                MarketGraphCard(
                    points: sharePricePoints,
                    tradeAt: tradeExecutionChartDate,
                    tradePrice: tradeExecutionPriceDouble
                )
                secondaryMetaCard
                tradeExplanationSection
            }
            .padding(.horizontal, 6)
            .padding(.top, 6)
            .padding(.bottom, 12)
        }
        .background(Theme.appBackground)
        .navigationTitle("")
        .navigationBarBackButtonHidden(true)
        .task(id: trade.id) {
            sharePricePoints = await viewModel.fetchTradeSymbolPriceHistory(symbol: trade.stock.symbol)
        }
    }

    private var trimmedTradeExplanation: String? {
        let t = (trade.explanation ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        return t.isEmpty ? nil : t
    }

    private var priorBuyExplanationForSell: String? {
        guard trade.action.uppercased() == "SELL" else { return nil }
        let currentId = trade.id
        let currentDate = parsedTradeDate(trade.created)

        let priorBuy = viewModel.trades
            .filter { candidate in
                guard candidate.stock.symbol == trade.stock.symbol else { return false }
                guard candidate.action.uppercased() == "BUY" else { return false }
                if let candidateDate = parsedTradeDate(candidate.created), let currentDate {
                    return candidateDate <= currentDate
                }
                return candidate.id < currentId
            }
            .max { lhs, rhs in
                if let lhsDate = parsedTradeDate(lhs.created), let rhsDate = parsedTradeDate(rhs.created) {
                    return lhsDate < rhsDate
                }
                return lhs.id < rhs.id
            }

        let text = priorBuy?.explanation?.trimmingCharacters(in: .whitespacesAndNewlines)
        return (text?.isEmpty == false) ? text : nil
    }

    private func parsedTradeDate(_ isoString: String?) -> Date? {
        guard let isoString, !isoString.isEmpty else { return nil }
        let withFraction = ISO8601DateFormatter()
        withFraction.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        let plain = ISO8601DateFormatter()
        plain.formatOptions = [.withInternetDateTime]
        return withFraction.date(from: isoString) ?? plain.date(from: isoString)
    }

    @ViewBuilder
    private var tradeExplanationSection: some View {
        if let text = trimmedTradeExplanation {
            let reasonTitle = "REASON FOR \(trade.actionDisplayLabel)"
            explanationCard(title: reasonTitle, text: text)

            if let buyReason = priorBuyExplanationForSell {
                explanationCard(title: "REASON FOR BUY", text: buyReason)
            }
        }
    }

    private func explanationCard(title: String, text: String) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title)
                .appStyle(.metricLabel)
            Text(text)
                .detailBody()
        }
        .padding(.vertical, 10)
        .padding(.horizontal, 10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Theme.rowBackground, in: RoundedRectangle(cornerRadius: Theme.cardCornerRadius))
    }

    private var headerCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                Button {
                    dismiss()
                } label: {
                    Image(systemName: "chevron.left")
                        .font(.headline)
                        .foregroundStyle(.white)
                }
                .accessibilityLabel("Back")

                VStack(alignment: .leading, spacing: 2) {
                    Text("\(trade.stock.symbol) · \(trade.stock.company ?? trade.stock.symbol)")
                        .appStyle(.screenHeadline)
                        .lineLimit(1)

                    Text(formatTradeDateTime(trade.created))
                        .appStyle(.screenSubline)
                        .lineLimit(1)
                }

                Spacer()

                tradeActionBadge
            }

            tradeMetricsRow
                .padding(.top, 10.4)
        }
        .padding(.vertical, 6)
        .padding(.horizontal, 8)
        .background(Theme.rowBackground, in: RoundedRectangle(cornerRadius: Theme.cardCornerRadius))
    }

    private var tradeMetricsRow: some View {
        HStack(alignment: .top, spacing: 10) {
            ForEach(Array(topTradeMetricCells.enumerated()), id: \.offset) { _, cell in
                MetricColumn(title: cell.title, value: cell.value, valueColor: cell.color)
            }
            Spacer()
        }
    }

    private var topTradeMetricCells: [(title: String, value: String, color: Color)] {
        let px = decimal(from: trade.price)
        let current = decimal(from: trade.stock.price)
        let sh = Decimal(trade.shares)
        let avgBuy = decimal(from: trade.cost)

        switch trade.action.uppercased() {
        case "BUY":
            let pnlDollars: Decimal? = {
                guard let px, let current else { return nil }
                return (current - px) * sh
            }()
            let pnl = pnlPercentBuy(buyPrice: px, currentPrice: current)
            return [
                ("BUY", formatCurrency(px), Theme.valuePrimary),
                ("CURRENT", formatCurrency(current), Theme.valuePrimary),
                ("P&L $", pnlDollars.map(formatSignedCurrency) ?? "—", Theme.signedColor(for: pnlDollars)),
                ("P&L %", formatPercent(pnl), Theme.signedColor(for: pnl)),
            ]
        case "SELL":
            let pnl = pnlPercentSell(sellPrice: px, avgCost: avgBuy)
            let pnlDollars: Decimal? = {
                guard let px, let avgBuy else { return nil }
                return (px - avgBuy) * sh
            }()
            return [
                ("BUY", formatCurrency(avgBuy), Theme.valuePrimary),
                ("SELL", formatCurrency(px), Theme.valuePrimary),
                ("P&L $", pnlDollars.map(formatSignedCurrency) ?? "—", Theme.signedColor(for: pnlDollars)),
                ("P&L %", formatPercent(pnl), Theme.signedColor(for: pnl)),
            ]
        default:
            let pnlDollars: Decimal? = {
                guard let px, let current else { return nil }
                return (current - px) * sh
            }()
            let pnl = pnlPercentBuy(buyPrice: px, currentPrice: current)
            return [
                ("PRICE", formatCurrency(px), Theme.valuePrimary),
                ("CURRENT", formatCurrency(current), Theme.valuePrimary),
                ("P&L $", pnlDollars.map(formatSignedCurrency) ?? "—", Theme.signedColor(for: pnlDollars)),
                ("P&L %", formatPercent(pnl), Theme.signedColor(for: pnl)),
            ]
        }
    }

    private var secondaryMetaCard: some View {
        let px = decimal(from: trade.price)
        let current = decimal(from: trade.stock.price)
        let sh = Decimal(trade.shares)
        let value: Decimal? = {
            if trade.action.uppercased() == "BUY" {
                return (current ?? px).map { sh * $0 }
            }
            return px.map { sh * $0 }
        }()

        return HStack(alignment: .top, spacing: 10) {
            MetricColumn(title: "VALUE", value: formatCurrency(value))
            MetricColumn(
                title: "EXCHANGE",
                value: normalizedMeta(trade.stock.exchange),
                valueColor: Theme.secondaryText
            )
            MetricColumn(
                title: "SECTOR",
                value: normalizedMeta(trade.stock.sector),
                valueColor: Theme.secondaryText
            )
            MetricColumn(title: "SHARES", value: String(trade.shares))
            Spacer()
        }
        .cardSurface()
    }

    private func pnlPercentBuy(buyPrice: Decimal?, currentPrice: Decimal?) -> Double? {
        guard let buyPrice, buyPrice != 0, let currentPrice else { return nil }
        let pct = ((currentPrice / buyPrice) - 1) * 100
        return NSDecimalNumber(decimal: pct).doubleValue
    }

    private func pnlPercentSell(sellPrice: Decimal?, avgCost: Decimal?) -> Double? {
        guard let sellPrice, let avgCost, avgCost != 0 else { return nil }
        let pct = ((sellPrice / avgCost) - 1) * 100
        return NSDecimalNumber(decimal: pct).doubleValue
    }

    private func normalizedMeta(_ value: String?) -> String {
        guard let value, !value.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return "—"
        }
        return value
    }

    private func decimal(from text: String?) -> Decimal? {
        guard let text, !text.isEmpty else { return nil }
        return Decimal(string: text)
    }

    private func formatCurrency(_ value: Decimal?) -> String {
        Theme.formatCurrency(value, nilPlaceholder: "—")
    }

    private func formatSignedCurrency(_ value: Decimal) -> String {
        let formatted = formatCurrency(abs(value))
        if value > 0 { return "+\(formatted)" }
        if value < 0 { return "-\(formatted)" }
        return formatted
    }

    private func formatPercent(_ value: Double?) -> String {
        guard let value else { return "—" }
        return String(format: "%@%.2f%%", value >= 0 ? "+" : "", value)
    }

    private var tradeActionBadge: some View {
        Text(trade.actionDisplayLabel)
            .font(.headline)
            .fontWeight(.semibold)
            .foregroundStyle(trade.actionDisplayColor)
            .lineLimit(1)
            .minimumScaleFactor(0.75)
    }

    private func formatTradeDateTime(_ isoString: String?) -> String {
        guard let isoString, !isoString.isEmpty else { return "—" }
        let withFraction = ISO8601DateFormatter()
        withFraction.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        let plain = ISO8601DateFormatter()
        plain.formatOptions = [.withInternetDateTime]
        let date = withFraction.date(from: isoString) ?? plain.date(from: isoString)
        guard let date else { return isoString }

        let out = DateFormatter()
        out.dateStyle = .medium
        out.timeStyle = .short
        return out.string(from: date)
    }
}
