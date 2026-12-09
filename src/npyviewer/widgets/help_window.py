"""The Help window: searchable user guide with screenshots."""

import re

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QKeySequence, QShortcut, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (
    QLabel, QLineEdit, QListWidget, QListWidgetItem, QSplitter, QTextBrowser, QTextEdit,
    QVBoxLayout, QWidget,
)

from ..help import IMAGES, TOPICS
from .theme import help_css

def _plain(html: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html)).lower()


class HelpWindow(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent, Qt.Window)
        self.setWindowTitle("NPY Viewer - User guide")
        self.resize(1100, 780)
        self._search_text = {t["id"]: (t["title"] + " " + t["keywords"] + " " + _plain(t["html"])).lower()
                             for t in TOPICS}

        self.search = QLineEdit()
        self.search.setPlaceholderText("Search the guide…  (e.g. heatmap, zoom, pickle)")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._on_search)

        self.topics = QListWidget()
        for t in TOPICS:
            item = QListWidgetItem(t["title"])
            item.setData(Qt.UserRole, t["id"])
            self.topics.addItem(item)
        self.topics.currentItemChanged.connect(self._on_topic)
        self.no_match = QLabel("No topic matches.")
        self.no_match.setStyleSheet("color: #888; padding: 4px")
        self.no_match.hide()

        self.browser = QTextBrowser()
        self.browser.setOpenLinks(False)
        self.browser.anchorClicked.connect(self._on_link)
        self.browser.setSearchPaths([str(IMAGES)])
        self.browser.document().setDefaultStyleSheet(help_css())

        left = QWidget()
        lay = QVBoxLayout(left)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.search)
        lay.addWidget(self.topics)
        lay.addWidget(self.no_match)
        hint = QLabel("F1 opens this guide from anywhere.\n"
                      "Hover over buttons and options for short explanations.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #666; font-size: 9pt")
        lay.addWidget(hint)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(self.browser)
        splitter.setSizes([260, 840])
        outer = QVBoxLayout(self)
        outer.addWidget(splitter)

        QShortcut(QKeySequence.Find, self, self.search.setFocus)
        QShortcut(QKeySequence(Qt.Key_Escape), self, self.close)
        self.topics.setCurrentRow(0)

    # ------------------------------------------------------------------ api
    def show_topic(self, topic_id: str | None = None) -> None:
        if topic_id:
            for i in range(self.topics.count()):
                item = self.topics.item(i)
                if item.data(Qt.UserRole) == topic_id:
                    if item.isHidden():
                        self.search.clear()
                    self.topics.setCurrentItem(item)
                    break
        self.show()
        self.raise_()
        self.activateWindow()

    # ------------------------------------------------------------- internals
    def _on_topic(self, item, _prev=None) -> None:
        if item is None:
            return
        topic = next(t for t in TOPICS if t["id"] == item.data(Qt.UserRole))
        self.browser.setHtml(topic["html"])
        self._highlight()

    def _on_link(self, url: QUrl) -> None:
        if url.scheme() == "topic":
            self.show_topic(url.path())
        elif url.scheme() in ("http", "https", "file"):
            QDesktopServices.openUrl(url)

    def _on_search(self, text: str) -> None:
        words = text.lower().split()
        first_visible = None
        for i in range(self.topics.count()):
            item = self.topics.item(i)
            hay = self._search_text[item.data(Qt.UserRole)]
            visible = all(w in hay for w in words)
            item.setHidden(not visible)
            if visible and first_visible is None:
                first_visible = item
        self.no_match.setVisible(first_visible is None)
        current = self.topics.currentItem()
        if first_visible is not None and (current is None or current.isHidden()):
            self.topics.setCurrentItem(first_visible)
        else:
            self._highlight()

    def _highlight(self) -> None:
        """Mark every occurrence of the search words in the shown topic."""
        words = [w for w in self.search.text().split() if len(w) > 1]
        fmt = QTextCharFormat()
        fmt.setBackground(QColor("#ffe066"))
        fmt.setForeground(QColor("#202020"))  # (readable on dark themes too)
        selections, first = [], None
        doc = self.browser.document()
        for word in words:
            cursor = QTextCursor(doc)
            while True:
                cursor = doc.find(word, cursor)
                if cursor.isNull():
                    break
                sel = QTextEdit.ExtraSelection()
                sel.cursor, sel.format = cursor, fmt
                selections.append(sel)
                if first is None or cursor.position() < first.position():
                    first = QTextCursor(cursor)
        self.browser.setExtraSelections(selections)
        if first is not None:
            self.browser.setTextCursor(first)
            self.browser.ensureCursorVisible()
