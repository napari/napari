from __future__ import annotations

import weakref
from collections.abc import Callable, Sequence
from typing import ClassVar

from qtpy.QtCore import (
    QEasingCurve,
    QPoint,
    QPropertyAnimation,
    QRect,
    QSize,
    Qt,
    QTimer,
)
from qtpy.QtWidgets import (
    QApplication,
    QDialog,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from superqt import QElidingLabel
from superqt.utils import CodeSyntaxHighlight

from napari._qt.qt_resources import QColoredSVGIcon
from napari.settings import get_settings
from napari.utils.notifications import Notification, NotificationSeverity
from napari.utils.theme import get_theme

ActionSequence = Sequence[tuple[str, Callable[['NapariQtNotification'], None]]]


class NapariQtNotification(QDialog):
    """Notification dialog frame, appears at the bottom right of the canvas.

    By default, only the first line of the notification is shown, and the text
    is elided.  Double-clicking on the text (or clicking the chevron icon) will
    expand to show the full notification.  The dialog will autmatically
    disappear in ``DISMISS_AFTER`` milliseconds, unless hovered or clicked.

    Parameters
    ----------
    message : str
        The message that will appear in the notification
    severity : str or NotificationSeverity, optional
        Severity level {'error', 'warning', 'info', 'none'}.  Will determine
        the icon associated with the message.
        by default NotificationSeverity.WARNING.
    source : str, optional
        A source string for the notifcation (intended to show the module and
        or package responsible for the notification), by default None
    actions : list of tuple, optional
        A sequence of 2-tuples, where each tuple is a string and a callable.
        Each tuple will be used to create button in the dialog, where the text
        on the button is determine by the first item in the tuple, and a
        callback function to call when the button is pressed is the second item
        in the tuple. by default ()
    """

    MAX_OPACITY = 0.9
    FADE_IN_RATE = 220
    FADE_OUT_RATE = 120
    DISMISS_AFTER = 4000
    MIN_WIDTH = 400
    MIN_EXPANSION = 18

    message: QElidingLabel
    source_label: QLabel
    severity_icon: QLabel

    _instances: ClassVar[
        list[weakref.ReferenceType[NapariQtNotification]]
    ] = []

    def __init__(
        self,
        message: str,
        severity: str | NotificationSeverity = 'WARNING',
        source: str | None = None,
        actions: ActionSequence = (),
        parent=None,
    ) -> None:
        super().__init__(parent=parent)

        if parent and hasattr(parent, 'resized'):
            parent.resized.connect(self.move_to_bottom_right)

        self.setupUi()
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setup_buttons(actions)
        self.setMouseTracking(True)

        self._update_icon(str(severity))
        self.message.setText(message)
        if source:
            self.source_label.setText(f'Source: {source}')

        self.close_button.clicked.connect(self.close)
        self.expand_button.clicked.connect(self.toggle_expansion)

        self.timer = QTimer(parent=self)
        self.opacity = QGraphicsOpacityEffect(parent=self)
        self.setGraphicsEffect(self.opacity)
        self.opacity_anim = QPropertyAnimation(
            self.opacity, b'opacity', parent=self
        )
        self.geom_anim = QPropertyAnimation(self, b'geometry', parent=self)
        self.move_to_bottom_right()

    def _update_icon(self, severity: str):
        """Update the icon to match the severity level."""
        from napari.settings import get_settings
        from napari.utils.theme import get_theme

        settings = get_settings()
        theme = get_theme(settings.appearance.theme)
        color = getattr(theme, severity, theme.icon).as_hex()
        icon = QColoredSVGIcon.from_resources(severity)
        self.severity_icon.setPixmap(icon.colored(color=color).pixmap(15, 15))

    def move_to_bottom_right(self, offset=(8, 8)):
        """Position widget at the bottom right edge of the parent."""
        if not self.parent():
            return
        sz = self.parent().size() - self.size() - QSize(*offset)
        self.move(QPoint(sz.width(), sz.height()))

    def slide_in(self):
        """Run animation that fades in the dialog with a slight slide up."""
        geom = self.geometry()
        self.geom_anim.setDuration(self.FADE_IN_RATE)
        self.geom_anim.setStartValue(geom.translated(0, 20))
        self.geom_anim.setEndValue(geom)
        self.geom_anim.setEasingCurve(QEasingCurve.Type.OutQuad)
        # fade in
        self.opacity_anim.setDuration(self.FADE_IN_RATE)
        self.opacity_anim.setStartValue(0)
        self.opacity_anim.setEndValue(self.MAX_OPACITY)
        self.geom_anim.start()
        self.opacity_anim.start()

    def show(self):
        """Show the message with a fade and slight slide in from the bottom."""
        super().show()
        self._instances.append(weakref.ref(self))
        self.slide_in()
        if self.DISMISS_AFTER > 0:
            self.timer.setInterval(self.DISMISS_AFTER)
            self.timer.setSingleShot(True)
            self.timer.timeout.connect(self.close_with_fade)
        parent = self.parent()
        if parent is None or parent.isActiveWindow():
            if parent is not None:
                for ref in self._instances:
                    if (notification := ref()) is None:
                        self._instances.remove(ref)
                    else:
                        notification.timer_stop()
            if self.DISMISS_AFTER > 0:
                self.timer.start()

    def enterEvent(self, event):
        """On hover, stop the self-destruct timer"""
        self.timer_stop()

    def leaveEvent(self, event):
        """On hover exit, restart the self-destruct timer"""
        self.timer_start()

    def timer_start(self):
        """Start the self-destruct timer"""
        if self.DISMISS_AFTER > 0:
            self.timer.start()

    def timer_stop(self):
        """Stop the self-destruct timer"""
        self.timer.stop()

    def mouseDoubleClickEvent(self, event):
        """Expand the notification on double click."""
        self.toggle_expansion()

    def close(self, *, start_next: bool = True):
        self.timer_stop()
        self.opacity_anim.stop()
        self.geom_anim.stop()
        for ref in list(self._instances):
            notification = ref()
            if notification in (None, self):
                self._instances.remove(ref)
            if notification is self:
                break
        parent = self.parent()

        if not start_next:
            return
        if isinstance(parent, QWidget):
            for ref in self._instances[::-1]:
                if (
                    notification := ref()
                ) is not None and not notification.underMouse():
                    notification.timer_start()
                    break
            parent.setFocus()
        super().close()

    def close_with_fade(self):
        """Fade out then close."""
        self.timer.stop()
        self.opacity_anim.stop()
        self.geom_anim.stop()

        self.opacity_anim.setDuration(self.FADE_OUT_RATE)
        self.opacity_anim.setStartValue(self.MAX_OPACITY)
        self.opacity_anim.setEndValue(0)
        self.opacity_anim.start()
        self.opacity_anim.finished.connect(self.close)

    def deleteLater(self) -> None:
        """stop all animations and timers before deleting"""
        self.opacity_anim.stop()
        self.geom_anim.stop()
        self.timer.stop()
        super().deleteLater()

    def toggle_expansion(self):
        """Toggle the expanded state of the notification frame."""
        self.contract() if self.property('expanded') else self.expand()
        self.timer.stop()

    def expand(self):
        """Expanded the notification so that the full message is visible."""
        self.message.setElideMode(Qt.TextElideMode.ElideNone)
        curr = self.geometry()
        self.geom_anim.setDuration(100)
        self.geom_anim.setStartValue(curr)
        new_height = self.sizeHint().height()
        if new_height < curr.height():
            # new height would shift notification down, ensure some expansion
            new_height = curr.height() + self.MIN_EXPANSION
        delta = new_height - curr.height()
        self.geom_anim.setEndValue(
            QRect(curr.x(), curr.y() - delta, curr.width(), new_height)
        )
        self.geom_anim.setEasingCurve(QEasingCurve.Type.OutQuad)
        self.geom_anim.start()
        self.setProperty('expanded', True)
        self.style().unpolish(self.expand_button)
        self.style().polish(self.expand_button)

    def contract(self):
        """Contract notification to a single elided line of the message."""
        self.message.setElideMode(Qt.TextElideMode.ElideRight)
        geom = self.geometry()
        self.geom_anim.setDuration(100)
        self.geom_anim.setStartValue(geom)
        dlt = geom.height() - self.minimumHeight()
        self.geom_anim.setEndValue(
            QRect(geom.x(), geom.y() + dlt, geom.width(), geom.height() - dlt)
        )
        self.geom_anim.setEasingCurve(QEasingCurve.Type.OutQuad)
        self.geom_anim.start()
        self.setProperty('expanded', False)
        self.style().unpolish(self.expand_button)
        self.style().polish(self.expand_button)

    def setupUi(self):
        """Set up the UI during initialization."""
        self.setWindowFlags(Qt.WindowType.SubWindow)
        self.setMinimumWidth(self.MIN_WIDTH)
        self.setMaximumWidth(self.MIN_WIDTH)
        self.setSizeGripEnabled(False)
        self.setModal(False)
        self.verticalLayout = QVBoxLayout(self)
        self.verticalLayout.setContentsMargins(2, 2, 2, 2)
        self.verticalLayout.setSpacing(0)

        self.row1_widget = QWidget(self)
        self.row1 = QHBoxLayout(self.row1_widget)
        self.row1.setContentsMargins(12, 12, 12, 8)
        self.row1.setSpacing(4)
        self.severity_icon = QLabel(self.row1_widget)
        self.severity_icon.setObjectName('severity_icon')
        self.severity_icon.setMinimumWidth(30)
        self.severity_icon.setMaximumWidth(30)
        self.row1.addWidget(
            self.severity_icon, alignment=Qt.AlignmentFlag.AlignTop
        )
        self.message = QElidingLabel()
        self.message.setWordWrap(True)
        self.message.setIndent(0)
        self.message.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.message.setMinimumWidth(self.MIN_WIDTH - 200)
        self.message.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.row1.addWidget(self.message, alignment=Qt.AlignmentFlag.AlignTop)
        self.expand_button = QPushButton(self.row1_widget)
        self.expand_button.setObjectName('expand_button')
        self.expand_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.expand_button.setMaximumWidth(20)
        self.expand_button.setFlat(True)

        self.row1.addWidget(
            self.expand_button, alignment=Qt.AlignmentFlag.AlignTop
        )
        self.close_button = QPushButton(self.row1_widget)
        self.close_button.setObjectName('close_button')
        self.close_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.close_button.setMaximumWidth(20)
        self.close_button.setFlat(True)

        self.row1.addWidget(
            self.close_button, alignment=Qt.AlignmentFlag.AlignTop
        )
        self.verticalLayout.addWidget(self.row1_widget, 1)
        self.row2_widget = QWidget(self)
        self.row2_widget.setObjectName('notification_actions')
        self.row2_widget.hide()
        self.row2 = QHBoxLayout(self.row2_widget)
        self.source_label = QLabel(self.row2_widget)
        self.source_label.setObjectName('source_label')
        self.row2.addWidget(
            self.source_label, alignment=Qt.AlignmentFlag.AlignBottom
        )
        self.row2.addStretch()
        self.row2.setContentsMargins(12, 2, 16, 12)
        self.row2_widget.setMaximumHeight(34)
        self.verticalLayout.addWidget(self.row2_widget, 0)
        self.setProperty('expanded', False)
        self.ensurePolished()
        self.setMinimumHeight(self.verticalLayout.minimumSize().height())
        self.resize(self.MIN_WIDTH, self.minimumHeight())

    def setup_buttons(self, actions: ActionSequence = ()):
        """Add buttons to the dialog.

        Parameters
        ----------
        actions : tuple, optional
            A sequence of 2-tuples, where each tuple is a string and a
            callable. Each tuple will be used to create button in the dialog,
            where the text on the button is determine by the first item in the
            tuple, and a callback function to call when the button is pressed
            is the second item in the tuple. by default ()
        """
        if isinstance(actions, dict):
            actions = list(actions.items())

        for text, callback in actions:
            btn = QPushButton(text)

            def call_back_with_self(callback_, self):
                """
                We need a higher order function this to capture the reference to self.
                """

                def _inner():
                    return callback_(self)

                return _inner

            btn.clicked.connect(call_back_with_self(callback, self))
            btn.clicked.connect(self.close_with_fade)
            self.row2.addWidget(btn)
        if actions:
            self.row2_widget.show()
            self.setMinimumHeight(
                self.row2_widget.maximumHeight() + self.minimumHeight()
            )

    def sizeHint(self):
        """Return the size required to show the entire message."""
        return QSize(
            super().sizeHint().width(),
            self.height()
            - self.message.height()
            + self.message.heightForWidth(self.message.width()),
        )

    @classmethod
    def from_notification(
        cls, notification: Notification, parent: QWidget = None
    ) -> NapariQtNotification:
        from napari.utils.notifications import ErrorNotification

        if isinstance(notification, ErrorNotification):

            def show_tb(notification_dialog):
                tbdialog = TracebackDialog(
                    notification, notification_dialog.parent()
                )
                tbdialog.show()

            actions = (
                *tuple(notification.actions),
                ('View Traceback', show_tb),
            )
        else:
            actions = notification.actions

        return cls(
            message=notification.message,
            severity=notification.severity,
            source=notification.source,
            actions=actions,
            parent=parent,
        )

    @classmethod
    def show_notification(cls, notification: Notification) -> None:
        from napari._qt.qt_main_window import _QtMainWindow
        from napari.settings import get_settings

        settings = get_settings()

        # after https://github.com/napari/napari/issues/2370,
        # the os.getenv can be removed (and NAPARI_CATCH_ERRORS retired)

        if (
            notification.severity
            >= settings.application.gui_notification_level
            and (main_window := _QtMainWindow.current())
            and main_window.isVisible()
        ):
            main_window._show_notification_in_main_thread(notification)


def _debug_tb(tb):
    import pdb

    from napari._qt.utils import event_hook_removed

    QApplication.processEvents()
    QApplication.processEvents()
    with event_hook_removed():
        print(  # noqa: T201
            "Entering debugger. Type 'q' to return to napari.\n"
        )
        pdb.post_mortem(tb)
        print('\nDebugging finished. Napari active again.')  # noqa: T201


class TracebackDialog(QDialog):
    def __init__(self, exception, parent=None) -> None:
        super().__init__(parent=parent)
        self.exception = exception
        self.setModal(True)
        self.setLayout(QVBoxLayout())
        self.resize(650, 270)
        text = QTextEdit()
        theme = get_theme(get_settings().appearance.theme)
        _highlight = CodeSyntaxHighlight(
            text.document(), 'python', theme.syntax_style
        )
        text.setText(exception.as_text())
        text.setReadOnly(True)
        self.btn = QPushButton('Enter Debugger')
        self.btn.clicked.connect(self._enter_debug_mode)
        self.layout().addWidget(text)
        self.layout().addWidget(self.btn, 0, Qt.AlignmentFlag.AlignRight)

    def _enter_debug_mode(self):
        self.btn.setText(
            'Now Debugging. Please quit debugger in console to continue'
        )
        _debug_tb(self.exception.__traceback__)
        self.btn.setText('Enter Debugger')
